// @ts-check
/**
 * Sensor health + display health, pure logic (no DOM). Backend: GET /api/x/player/runs/{run}/health?seq=&frame= and
 * .../health/sequence?seq= (backend/gtdebug_backend/sensors/health.py). Guide: features/sensor_health.md.
 *
 * - Sensor health = what the DATA holds (backend): rows per sensor / radar device / camera / ego / GT, items ok|warn|fail.
 * - Display health = what is DRAWN vs AVAILABLE in this browser (displayAccounting): points per sensor through the tab
 *   filters, the settings filters and the decimation cap; cameras (image loaded / failed / hidden); boxes; renderer.
 *   Every line ends in a verdict `where`: 'data' (missing in the bundle), 'display' (in the bundle, not shown) or 'ok'.
 */

export const STATUSES = ['ok', 'warn', 'fail'];
const RANK = { ok: 0, warn: 1, fail: 2 };
/** strip cell codes of the backend: 0 ok, 1 warn, 2 fail, 3 not captured by design, -1 not evaluated */
export const CODE_STATUS = /** @type {Record<string, string>} */ ({ '0': 'ok', '1': 'warn', '2': 'fail', '3': 'skip', '-1': 'none' });

/** @param {Array<string | null | undefined>} list */
export function worstStatus(list) {
  let w = 'ok';
  for (const s of list) if (s && (RANK[/** @type {'ok'} */ (s)] ?? -1) > RANK[/** @type {'ok'} */ (w)]) w = s;
  return w;
}

/** @param {number} code */
export function codeStatus(code) { return CODE_STATUS[String(code)] || 'none'; }

/** Colour token per status (CSS custom properties of the theme). @param {string} st */
export function statusColorVar(st) {
  return st === 'ok' ? '--ok' : st === 'warn' ? '--warn' : st === 'fail' ? '--err' : st === 'skip' ? '--below' : '--bg-2';
}

/**
 * A documented finding (docs/ground_truth/11_findings.md, e.g. F-58) reported as its own item by the backend carries
 * `known: "<id>"` (sensors/health.py). Only that flag counts, never the item's text, and never a `fail`: such items stay
 * listed but do not light the badge. The backend already leaves them out of row status, counts and the sequence strip.
 * @param {any} item
 */
export function knownFinding(item) {
  return item && typeof item.known === 'string' && item.known && item.status !== 'fail' ? item.known : null;
}

/** Status of a row without its known items. @param {any} row */
export function rowStatus(row) {
  return worstStatus((row.items || []).filter((/** @type {any} */ i) => !knownFinding(i)).map((/** @type {any} */ i) => i.status));
}

/**
 * Frame health without the known findings: {status, counts {ok, warn, fail}, known [{row, title, status, value, finding}]}.
 * From the rows when the answer has them, else from the summary the backend computed (which already excludes them).
 * @param {any} frame
 */
export function frameStatus(frame) {
  const s = (frame && frame.summary) || {};
  const counts = { ok: 0, warn: 0, fail: 0, ...(s.counts || {}) };
  /** @type {Array<{row: string, title: string, status: string, value: any, finding: string}>} */
  const known = [];
  if (Array.isArray(frame && frame.rows)) {
    counts.ok = counts.warn = counts.fail = 0;
    const rs = [];
    for (const r of frame.rows) {
      const live = [];
      for (const i of r.items || []) {
        const f = knownFinding(i);
        if (f) known.push({ row: r.id, title: i.title, status: i.status, value: i.value, finding: f });
        else { counts[/** @type {'ok'} */ (i.status)] = (counts[/** @type {'ok'} */ (i.status)] || 0) + 1; live.push(i.status); }
      }
      rs.push(worstStatus(live));
    }
    return { status: worstStatus(rs), counts, known };
  }
  for (const w of s.known || []) known.push({ row: w.row, title: w.title, status: w.status, value: w.value, finding: w.known });
  return { status: s.status || (counts.fail ? 'fail' : counts.warn ? 'warn' : 'ok'), counts, known };
}

/** Header chip: {status, text, title} from the frame health (and the sequence summary when loaded). @param {any} frame @param {any} [seq] */
export function chipState(frame, seq) {
  if (!frame) return { status: 'none', text: 'health …', title: 'Sensor health: loading' };
  const s = frameStatus(frame);
  const c = s.counts;
  const bad = ((frame.summary || {}).worst || []).slice(0, 4)
    .map((/** @type {any} */ w) => `${w.status.toUpperCase()} ${w.row} · ${w.title}: ${fmtValue(w.value)}`);
  const known = s.known.map((k) => `KNOWN ${k.finding} ${k.row} · ${k.title}: ${fmtValue(k.value)} (listed, not counted)`);
  const kn = seq && seq.summary && Array.isArray(seq.summary.known) ? seq.summary.known : [];
  const seqLine = seq && seq.summary ? `sequence: ${seq.summary.counts.fail} fail / ${seq.summary.counts.warn} warn cells over ${seq.frames.length} frames${kn.length ? ` (known, not counted: ${kn.map((/** @type {any} */ k) => `${k.known} ${k.row} in ${k.frames} frames`).join(', ')})` : ''}` : '';
  const nKnown = s.known.length ? ` · ${s.known.length} known` : '';
  const text = s.status === 'ok' ? `health ok${nKnown}` : `${c.fail ? c.fail + ' fail' : ''}${c.fail && c.warn ? ' · ' : ''}${c.warn ? c.warn + ' warn' : ''}${nKnown}`;
  return { status: s.status || 'none', text, title: ['Sensor health of this frame (data, not display)', ...bad, ...known, seqLine].filter(Boolean).join('\n') };
}

/** @param {any} v */
export function fmtValue(v) {
  if (v === null || v === undefined) return '—';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toPrecision(4);
  return String(v);
}

/**
 * Strip model from a sequence answer: rows (radar devices nested under their radar unless `collapse`), one cell per
 * evaluated frame, the column of the current frame. `collapse` hides device rows (their worst status shows on the
 * radar row as `devices`).
 * @param {any} seq backend sequence health
 * @param {number} current frame index on screen
 * @param {{collapse?: boolean}} [o]
 */
export function stripModel(seq, current, o = {}) {
  if (!seq || !Array.isArray(seq.rows)) return { rows: [], frames: [], currentCol: -1 };
  const frames = /** @type {number[]} */ (seq.frames || []);
  const rows = [];
  for (let r = 0; r < seq.rows.length; r++) {
    const row = seq.rows[r];
    if (o.collapse && row.parent) continue;
    const codes = /** @type {number[]} */ (seq.cells[r] || []);
    const reasons = (seq.reasons || {})[row.id] || {};
    const cells = frames.map((f, k) => ({ frame: f, code: codes[k] ?? -1, status: codeStatus(codes[k] ?? -1), reason: reasons[String(f)] || '' }));
    if (o.collapse && row.kind === 'radar') {
      // fold the device rows into the radar row (worst per frame)
      seq.rows.forEach((/** @type {any} */ d, j) => {
        if (d.parent !== row.id) return;
        cells.forEach((c, k) => {
          const dc = seq.cells[j][k];
          if (dc > c.code && dc !== 3) {
            c.code = dc; c.status = codeStatus(dc);
            c.reason = [c.reason, `${d.label}: ${((seq.reasons || {})[d.id] || {})[String(c.frame)] || ''}`].filter(Boolean).join('; ');
          }
        });
      });
    }
    const counts = { fail: cells.filter((c) => c.code === 2).length, warn: cells.filter((c) => c.code === 1).length };
    rows.push({ id: row.id, label: row.label, kind: row.kind, parent: row.parent || null, cells, counts, status: counts.fail ? 'fail' : counts.warn ? 'warn' : 'ok' });
  }
  return { rows, frames, currentCol: frames.indexOf(current) };
}

/** Column of a pixel x in a strip of `n` columns with cells `w` px wide. @param {number} x @param {number} n @param {number} w */
export function colAt(x, n, w) {
  const c = Math.floor(x / w);
  return c >= 0 && c < n ? c : -1;
}

/** Cell width so `n` columns fit `width` px (2..14 px). @param {number} width @param {number} n */
export function cellWidth(width, n) {
  return Math.max(2, Math.min(14, Math.floor(width / Math.max(1, n))));
}

/**
 * @typedef {Object} SensorDisplay
 * @property {string} id
 * @property {string} kind
 * @property {boolean} enabled sensor toggle in the toolbar
 * @property {boolean} loaded cloud in the client (false: request failed / still loading / 404)
 * @property {boolean} [missing] the frame has no points for this sensor (404 = data)
 * @property {number} total points in the bundle frame (header.total)
 * @property {number} received points received (after any backend stride)
 * @property {number} afterTab after the tab's value-range filters
 * @property {number} afterSettings after the settings filters (range, height, intensity, ROI)
 * @property {number} drawn after the decimation cap
 * @property {{strategy: string, cap: number, decimated: boolean}} decimation
 */

/**
 * Drawn vs available per sensor and camera, with a verdict where the gap comes from.
 * @param {{sensors: SensorDisplay[], cameras: any, boxes?: any, health?: any}} s
 */
export function displayAccounting(s) {
  const healthRows = new Map(((s.health && s.health.rows) || []).map((/** @type {any} */ r) => [r.id, r]));
  const sensors = (s.sensors || []).map((x) => {
    const tabRemoved = Math.max(0, x.received - x.afterTab);
    const setRemoved = Math.max(0, x.afterTab - x.afterSettings);
    const decRemoved = Math.max(0, x.afterSettings - x.drawn);
    /** @type {{where: string, text: string}} */
    let verdict;
    if (x.missing) verdict = { where: 'data', text: 'no points in the bundle for this frame' };
    else if (!x.loaded) verdict = { where: 'display', text: 'not loaded (request failed or still loading)' };
    else if (x.total === 0) verdict = { where: 'data', text: 'the bundle holds 0 points for this frame' };
    else if (!x.enabled) verdict = { where: 'display', text: 'hidden by the sensor toggle' };
    else if (x.drawn === 0) verdict = { where: 'display', text: `every point removed by ${tabRemoved ? 'the tab filters' : setRemoved ? 'the settings filters' : 'the decimation'}` };
    else if (x.received < x.total) verdict = { where: 'display', text: `backend sent ${x.received} of ${x.total} (stride)` };
    else if (tabRemoved || setRemoved || decRemoved) {
      const parts = [];
      if (tabRemoved) parts.push(`${tabRemoved} by tab filters`);
      if (setRemoved) parts.push(`${setRemoved} by settings filters`);
      if (decRemoved) parts.push(`${decRemoved} by decimation (${x.decimation.strategy}, cap ${x.decimation.cap})`);
      verdict = { where: 'display', text: `${x.drawn} of ${x.total} drawn: ${parts.join(', ')} removed` };
    } else verdict = { where: 'ok', text: `all ${x.total} drawn` };
    const hr = /** @type {any} */ (healthRows.get(x.id));
    return { ...x, removed: { tab: tabRemoved, settings: setRemoved, decimation: decRemoved }, verdict, data: hr ? hr.status : null };
  });
  const cams = s.cameras || { enabled: true, list: [] };
  const cameras = (cams.list || []).map((/** @type {any} */ c) => {
    const hr = /** @type {any} */ (healthRows.get(c.id));
    const img = hr ? (hr.items || []).find((/** @type {any} */ i) => i.id === 'image') : null;
    /** @type {{where: string, text: string}} */
    let verdict;
    if (!c.inFrame) verdict = { where: 'data', text: 'no calibration entry for this camera in the frame' };
    else if (!c.image) verdict = { where: 'data', text: 'camera: no image in the bundle' };
    else if (img && img.status === 'fail') verdict = { where: 'data', text: `camera image broken in the bundle (${fmtValue(img.value)})` };
    else if (!cams.enabled) verdict = { where: 'display', text: 'camera hidden by setting (cameras off)' };
    else if (c.state === 'failed') verdict = { where: 'display', text: 'camera image failed to load (the bundle has it)' };
    else if (c.state === 'loading') verdict = { where: 'display', text: 'camera image still loading' };
    else verdict = { where: 'ok', text: c.mode === 'rectified' ? '(rectified virtual pinhole)' : '(native image)' };
    return { ...c, verdict, data: hr ? hr.status : null };
  });
  const issues = [...sensors, ...cameras].filter((x) => x.verdict.where !== 'ok');
  return { sensors, cameras, boxes: s.boxes || null, issues, dataIssues: issues.filter((x) => x.verdict.where === 'data').length,
    displayIssues: issues.filter((x) => x.verdict.where === 'display').length };
}

/** Bottleneck line of the last load (core/stages.js history item). @param {{stages: Record<string, number>, bottleneck: string | null} | null | undefined} item */
export function stagesLine(item) {
  if (!item || !item.stages) return 'no load measured yet';
  const total = Object.values(item.stages).reduce((a, b) => a + b, 0);
  const b = item.bottleneck;
  return b ? `${b} ${Math.round(item.stages[b] || 0)} ms of ${Math.round(total)} ms` : `${Math.round(total)} ms`;
}
