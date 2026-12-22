// @ts-check
/**
 * Sensor sets, what the pages say about them (docs/architecture/SENSOR_SETS.md): the words, the chip "seen with: ...", the line per sensor of an
 * object. No DOM; tests: tests/frontend/test_sets.js. The sets and the set of every run come from GET /api/x/sensor_state/metrics/sets, the set an
 * answer was calculated with from its field `sensor_set`.
 */

/** The border of a set (section 5). Used when the module's own text did not arrive. */
export const BORDER = 'A sensor set says what the sensors could see of an object. It never changes what the model computed: boxes, scores and matches stay the same. "What would the model do without radar X?" needs a new model run.';
/** What the owner can do about an old store. */
export const OLD_STORE = 'This store has no tables per sensor of this version, so every answer is "as built". The module says what to do when a set is asked for.';
/** The choice that means "the set of the model itself". */
export const OWN = '';
export const AS_BUILT = 'as-built';

/** @typedef {{name: string, origin: string, values: any}} SetDoc */
/** @typedef {{sets: SetDoc[], invalid?: any[], runs: any[], parts: boolean | null, help?: string, old_store?: string}} Listing */

/** The values of a set in one short line. @param {any} v the `values` of a set, or the field `sensor_set` of an answer */
export function contentOf(v) {
  if (!v) return '';
  const cams = v.cameras === 'all' ? 'all cameras' : Array.isArray(v.cameras) ? (v.cameras.length ? `camera ${v.cameras.join(', ')}` : 'no camera') : '';
  const rad = v.radars === 'all' ? 'all radars' : Array.isArray(v.radars) ? (v.radars.length ? `radar ${v.radars.join(', ')}` : 'no radar') : '';
  const extra = [v.camera_range_m ? `cameras up to ${v.camera_range_m} m` : '', v.radar_max_age_ms ? `radar points up to ${v.radar_max_age_ms} ms old` : ''];
  return [cams, rad, v.lidar === false ? 'no lidar' : v.lidar === true ? 'lidar' : '', ...extra].filter(Boolean).join(' · ');
}

/** Where a set of a run came from, in words. @param {string} source assigned | config_name | default | asked | as_built @param {string} [config] */
export function sourceText(source, config) {
  if (source === 'assigned') return 'chosen by you';
  if (source === 'config_name') return config ? `from the name of the model's config (${config})` : "from the name of the model's config";
  if (source === 'default') return 'no rule for this model, so all sensors';
  if (source === 'asked') return 'chosen here';
  if (source === 'as_built') return 'the totals as the build wrote them';
  return '';
}

/** The options of a set dropdown: the model's own first, then the sets, then as built. @param {Listing | null} l @returns {{value: string, label: string, title: string}[]} */
export function options(l) {
  const out = [{ value: OWN, label: "the model's own", title: 'Each model is looked at with the set it uses itself' }];
  for (const s of (l && l.sets) || []) out.push({ value: s.name, label: s.name, title: contentOf(s.values) });
  out.push({ value: AS_BUILT, label: 'as built', title: 'The totals as the build wrote them' });
  return out;
}

/** The set of one run. @param {Listing | null} l @param {string} runId @returns {{set: string, source: string, problem: string, text: string, notes: string[], title: string} | null} */
export function runSet(l, runId) {
  const r = l && l.runs.find((x) => x.run_id === runId);
  if (!r) return null;
  const s = l && l.sets.find((x) => x.name === r.set);
  return { set: r.set, source: r.source, problem: r.problem ? String(r.problem) : '', text: sourceText(r.source, r.config_name), notes: r.notes || [], title: [contentOf(s && s.values), sourceText(r.source, r.config_name)].filter(Boolean).join('\n') };
}

/** The chip of an answer: "seen with: 1v5r". @param {any} info the field `sensor_set` @returns {{text: string, title: string} | null} */
export function chipOf(info) {
  if (!info || !info.name) return null;
  const lines = [contentOf(info), sourceText(info.source), ...(info.notes || [])].filter(Boolean);
  return { text: `seen with: ${info.name}`, title: lines.join('\n') };
}

/** Two runs: which set chose the objects, and a warning when the runs' own sets differ. @param {any} info @returns {{text: string, differs: boolean} | null} */
export function selectionOf(info) {
  const s = info && info.selection;
  if (!s) return null;
  return { text: `Objects chosen with: ${info.name}${s.chosen_by === 'first_run' ? ' (the set of the first run)' : ''}`, differs: s.same === false };
}

/** The set to ask with: a name the store does not list (gone, broken, or an old store without the tables) is no set. Without the listing (not there yet) the name stays.
 * @param {Listing | null} l @param {string} name @returns {string} */
export function usableSet(l, name) {
  if (!name || !l) return name || '';
  if (l.parts === false) return '';
  return name === AS_BUILT || l.sets.some((s) => s.name === name) ? name : '';
}

/** What to do with the answer of a set change when it comes: swap the view only if the sequence it was asked for is still the one on screen; else
 * the choice stays and the new sequence is loaded with it. @param {string} askedKey @param {string} nowKey @param {string} want @returns {{swap: boolean, reload: boolean, set: string}} */
export function applyOutcome(askedKey, nowKey, want) {
  return askedKey === nowKey ? { swap: true, reload: false, set: want } : { swap: false, reload: true, set: want };
}

/** Whether a bundle error means "this set is not usable" (fall back to as built) and not another refusal such as too many columns. @param {any} err */
export function setRefused(err) {
  const st = err && err.status;
  return !!st && st >= 400 && st < 500 && !/at most \d+ columns/i.test(String(err.message || ''));
}

/** Whether a kept result of Query & Cohorts was asked with another set or other runs than the screen shows now (the texts of the knobs are not compared). @param {string} lastBase @param {string} nowBase the JSON of the questions: [text, a, b, score, any, kind, set] */
export function setOrRunChanged(lastBase, nowBase) {
  try {
    const x = JSON.parse(lastBase), y = JSON.parse(nowBase);
    return [1, 2, 6].some((i) => x[i] !== y[i]);
  } catch { return true; }
}

/** A note as a line of a header: no dot at the end. @param {string} t */
export function noDot(t) { return String(t).replace(/[.\s]+$/, ''); }

/** The sentence under the dropdown. @param {Listing | null} l @param {string} chosen */
export function helpText(l, chosen) {
  return [l && l.help ? l.help : BORDER, chosen === AS_BUILT ? 'As built: the totals the build wrote, whatever the model uses.' : ''].filter(Boolean).join(' ');
}

/** The rows of a facts card for the sensors of one object: a camera line each, a radar line each, lidar last. Everything of lines is as the module gave it.
 * @param {any[]} lines @param {(key: string) => string} [hider] the words for the box that hides most (class and distance), from its object key @returns {{kind: string, sensor: string, text: string, off: boolean, title: string}[]} */
export function sensorRows(lines, hider) {
  const pct = (/** @type {any} */ v) => (typeof v === 'number' ? `${Math.round(v * 100)} %` : 'unknown');
  const rows = [];
  for (const l of lines || []) {
    let text = '';
    if (l.status === 'no_sensor') {
      text = 'no data in this frame';
    } else if (l.sensor_kind === 'camera') {
      text = l.centre_in_image === false && !(l.image_share > 0) ? 'not in its image' : `${pct(l.image_share)} of the box in the image, ${typeof l.hidden_share === 'number' ? `${pct(l.hidden_share)} of that hidden` : 'hidden share unknown'}${l.hidden_by_object_key && l.hidden_share > 0 ? ` by ${(hider && hider(l.hidden_by_object_key)) || 'another box'}` : ''}`;
    } else if (l.sensor_kind === 'radar') {
      text = `${l.points ?? 0} point${l.points === 1 ? '' : 's'}${typeof l.newest_age_ms === 'number' ? `, newest ${Math.round(l.newest_age_ms)} ms old` : ''}${l.points && l.points_in_set !== l.points ? `, ${l.points_in_set ?? 0} counted` : ''}`;
    } else if (l.sensor_kind === 'lidar') {
      text = `${l.points ?? 0} points`;
    }
    const off = l.in_set === false;
    rows.push({ kind: String(l.sensor_kind), sensor: l.sensor_kind === 'lidar' ? 'lidar' : `${l.sensor_kind} ${l.sensor}`, text: off ? `${text} (not in this set)` : text, off,
      title: off ? 'The chosen set does not count this sensor. Shown so that you see what it would add.' : '' });
  }
  return rows;
}

/** The sensors the set counts (shown), the rest (sensors outside the set and lidar) and the cameras that do not see the object (all folded). @param {{off: boolean, kind: string}[]} rows */
export function splitRows(rows) {
  const absent = rows.filter((r) => !r.off && r.kind === 'camera' && r.text === 'not in its image');       // the cameras that do not see the object: one line, folded
  return { on: rows.filter((r) => !r.off && r.kind !== 'lidar' && !absent.includes(r)), rest: rows.filter((r) => r.off || r.kind === 'lidar'), absent: absent.map((r) => r.sensor.replace(/^camera /, '')) };
}
