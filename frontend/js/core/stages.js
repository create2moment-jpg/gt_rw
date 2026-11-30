// @ts-check
/**
 * Per-stage timing of loads (where the time goes: storage read, CPU, GPU, network, render).
 *
 * Server-Timing contract (backend / model server): metric names from a fixed vocabulary with dur (ms) and desc,
 *   Server-Timing: ssd_read;dur=12.4;desc="3 files 41 MB", derive;dur=38.0, queue_wait;dur=0
 * plus client stages measured in the browser: network (time to response headers minus the server's own time),
 * transfer (body read), client_decode (camera image bitmaps), upload (WebGL buffer uploads), render (the frame drawn
 * after its data arrived). Aggregated per frame (core/progress.js: the core frame load AND the tabs' own requests of
 * that frame, e.g. the Sensor Player's points / stats / boxes; read-ahead of other frames separately): concurrent
 * requests count with their longest request, sequential bursts add up (wall-time view); the dominant stage is the
 * bottleneck. Missing headers: only the client stages. Headers only, no per-point work.
 */

/** @type {Record<string, {family: string, label: string}>} */
export const STAGES = {
  ram_hit: { family: 'storage', label: 'RAM' }, nvme_read: { family: 'storage', label: 'NVMe' }, ssd_read: { family: 'storage', label: 'SSD' },
  hdd_read: { family: 'storage', label: 'HDD' }, net_read: { family: 'storage', label: 'net read' }, mmap: { family: 'storage', label: 'mmap' },
  decode: { family: 'cpu', label: 'decode' }, compute: { family: 'cpu', label: 'compute' }, derive: { family: 'cpu', label: 'derive' },
  db_query: { family: 'cpu', label: 'DB query' }, encode: { family: 'cpu', label: 'encode' }, queue_wait: { family: 'cpu', label: 'queue' },
  gpu_h2d: { family: 'gpu', label: 'GPU load' }, gpu_compute: { family: 'gpu', label: 'GPU' }, gpu_d2h: { family: 'gpu', label: 'GPU read' },
  network: { family: 'network', label: 'net' }, transfer: { family: 'network', label: 'transfer' },
  client_decode: { family: 'render', label: 'img decode' }, upload: { family: 'gpu', label: 'upload' }, render: { family: 'render', label: 'render' },
};
export const FAMILIES = {
  storage: { emoji: '💾', label: 'storage' }, cpu: { emoji: '🧮', label: 'CPU' }, gpu: { emoji: '🎮', label: 'GPU' },
  network: { emoji: '🌐', label: 'network' }, render: { emoji: '🖼️', label: 'render' }, other: { emoji: '•', label: 'other' },
};

/** @param {string} name */
export function stageFamily(name) { return (STAGES[name] && STAGES[name].family) || 'other'; }

/** @param {string} s @param {string} sep split on `sep` outside double quotes */
function splitOutsideQuotes(s, sep) {
  const out = [];
  let cur = '', q = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '\\' && q && i + 1 < s.length) { cur += ch + s[++i]; continue; }
    if (ch === '"') q = !q;
    if (ch === sep && !q) { out.push(cur); cur = ''; } else cur += ch;
  }
  out.push(cur);
  return out;
}

/**
 * Parse a Server-Timing header into [{name, dur, desc}] (unknown names kept, dur 0 when absent, desc unquoted).
 * @param {string | null | undefined} header
 */
export function parseServerTiming(header) {
  if (!header) return [];
  /** @type {Array<{name: string, dur: number, desc: string}>} */
  const out = [];
  for (const part of splitOutsideQuotes(String(header), ',')) {
    if (!part.trim()) continue;
    const segs = splitOutsideQuotes(part, ';');
    const name = segs[0].trim();
    if (!/^[A-Za-z0-9_.-]+$/.test(name)) continue;
    let dur = 0, desc = '';
    for (const kv of segs.slice(1)) {
      const i = kv.indexOf('=');
      if (i < 0) continue;
      const k = kv.slice(0, i).trim().toLowerCase();
      let v = kv.slice(i + 1).trim();
      if (v.length >= 2 && v.startsWith('"') && v.endsWith('"')) v = v.slice(1, -1).replace(/\\(.)/g, '$1');
      if (k === 'dur') { const d = Number(v); dur = Number.isFinite(d) ? d : 0; } else if (k === 'desc') desc = v;
    }
    out.push({ name, dur, desc });
  }
  return out;
}

/**
 * Stages of one request: the server's metrics + client network / transfer.
 * @param {Array<{name: string, dur: number, desc?: string}>} server @param {number} toHeadersMs @param {number} bodyMs
 */
export function requestStages(server, toHeadersMs, bodyMs) {
  const serverMs = server.reduce((a, m) => a + (m.dur || 0), 0);
  return [...server.map((m) => ({ name: m.name, dur: m.dur || 0, desc: m.desc || '' })),
    { name: 'network', dur: Math.max(0, toHeadersMs - serverMs), desc: '' }, { name: 'transfer', dur: Math.max(0, bodyMs), desc: '' }];
}

/** Sum stages by name. @param {Array<{name: string, dur: number}>} list @param {Record<string, number>} [into] */
export function sumStages(list, into = {}) {
  for (const s of list) into[s.name] = (into[s.name] || 0) + (s.dur || 0);
  return into;
}

/** Longest duration per stage name over concurrent requests. @param {Array<{name: string, dur: number}>} list @param {Record<string, number>} [into] */
export function maxStages(list, into = {}) {
  /** @type {Record<string, number>} */
  const per = {};
  sumStages(list, per);
  for (const [n, d] of Object.entries(per)) into[n] = Math.max(into[n] || 0, d);
  return into;
}

/** The dominant stage {name, dur, family, share} or null. @param {Record<string, number>} stages */
export function bottleneck(stages) {
  /** @type {{name: string, dur: number} | null} */
  let best = null;
  let total = 0;
  for (const [n, d] of Object.entries(stages)) { total += d; if (!best || d > best.dur) best = { name: n, dur: d }; }
  if (!best || best.dur <= 0) return null;
  return { ...best, family: stageFamily(best.name), share: total > 0 ? best.dur / total : 0 };
}

/** Durations per family. @param {Record<string, number>} stages */
export function familyTotals(stages) {
  /** @type {Record<string, number>} */
  const out = {};
  for (const [n, d] of Object.entries(stages)) out[stageFamily(n)] = (out[stageFamily(n)] || 0) + d;
  return out;
}

/** "NVMe 12 ms · derive 38 ms · net 9 ms" (largest first, >= 1 ms). @param {Record<string, number>} stages @param {{emoji?: boolean, max?: number}} [o] */
export function stageText(stages, o = {}) {
  return Object.entries(stages).filter(([, d]) => d >= 1).sort((a, b) => b[1] - a[1]).slice(0, o.max ?? 5)
    .map(([n, d]) => `${o.emoji ? FAMILIES[/** @type {keyof typeof FAMILIES} */ (stageFamily(n))].emoji + ' ' : ''}${(STAGES[n] && STAGES[n].label) || n} ${Math.round(d)} ms`).join(' · ');
}

/** Per-run history of frame loads (Diagnostics "Performance"). */
export class StageHistory {
  /** @param {number} [max] */
  constructor(max = 200) {
    this.max = max;
    /** @type {Array<{run: string, stages: Record<string, number>, bottleneck: string | null, ahead: Record<string, number>}>} */
    this.items = [];
  }

  /**
   * One rendered frame: its own stages and (labelled apart, never in the frame's stages or bottleneck) the read-ahead
   * of other frames that ran meanwhile.
   * @param {string} run @param {Record<string, number>} stages @param {Record<string, number>} [ahead]
   */
  push(run, stages, ahead = {}) {
    const b = bottleneck(stages);
    this.items.push({ run, stages: { ...stages }, bottleneck: b ? b.name : null, ahead: { ...ahead } });
    if (this.items.length > this.max) this.items.shift();
  }

  /** {run: {frames, stages: {name: {p50, p95}}, bottleneck (most frequent), bottleneck_share, ahead: {name: {p50, p95}}}} */
  summary() {
    /** @type {Record<string, any>} */
    const out = {};
    const q = (/** @type {number[]} */ s, /** @type {number} */ p) => {
      const k = (s.length - 1) * p; const lo = Math.floor(k); const hi = Math.min(lo + 1, s.length - 1);
      return s[lo] + (s[hi] - s[lo]) * (k - lo);
    };
    for (const run of new Set(this.items.map((i) => i.run))) {
      const rows = this.items.filter((i) => i.run === run);
      /** @type {Record<string, number[]>} */
      const by = {};
      /** @type {Record<string, number[]>} */
      const byAhead = {};
      /** @type {Record<string, number>} */
      const bn = {};
      for (const r of rows) {
        for (const [n, d] of Object.entries(r.stages)) (by[n] = by[n] || []).push(d);
        for (const [n, d] of Object.entries(r.ahead || {})) (byAhead[n] = byAhead[n] || []).push(d);
        if (r.bottleneck) bn[r.bottleneck] = (bn[r.bottleneck] || 0) + 1;
      }
      const pct = (/** @type {Record<string, number[]>} */ m) => {
        /** @type {Record<string, {p50: number, p95: number}>} */
        const o = {};
        for (const [n, xs] of Object.entries(m)) { const s = xs.slice().sort((a, b) => a - b); o[n] = { p50: q(s, 0.5), p95: q(s, 0.95) }; }
        return o;
      };
      const top = Object.entries(bn).sort((a, b) => b[1] - a[1])[0];
      out[run] = { frames: rows.length, stages: pct(by), bottleneck: top ? top[0] : null, bottleneck_share: top ? top[1] / rows.length : 0,
        ahead: pct(byAhead) };
    }
    return out;
  }
}

export const stageHistory = new StageHistory();
