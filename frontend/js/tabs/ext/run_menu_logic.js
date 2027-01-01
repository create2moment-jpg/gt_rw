// @ts-check
/**
 * The run menu of the top bar, its logic: one entry per capture, original data set and overnight run; the search (words and days such as
 * "2026-12-31", "31 dec", "today"), the kinds, the order, the groups by day, and what may be deleted. No page needed; the page is run_menu.js,
 * the tests are tests/frontend/test_run_menu.js. Times are shown and searched in the local time of the browser.
 */

/** @typedef {'night' | 'rehearsal' | 'capture' | 'sensors' | 'original'} Kind */
/** @typedef {{folder?: string | null, recordings?: number | null, evaluated?: number | null, left_out?: number | null, frames?: number | null, boxes?: number | null, models?: string[],
 *   can_delete?: boolean, why?: string, note?: string, shared?: boolean}} NightInfo  one value of GET nights; unknown = null; note: why the numbers are not known;
 *   shared: the folder is not of this run alone */
/** @typedef {{name: string, started: number | null, config: string, rehearsal: boolean, run: any, use: any, names?: string[]}} Night  an overnight run with results (night_menu.js); names: all runs that wrote to its folder */
/**
 * @typedef {Object} Entry
 * @property {string} key unique in the menu: the run id of a capture, "night:<name>" of a night
 * @property {Kind} kind
 * @property {string} id the raw id: run id, or the name of the run in Run Control
 * @property {string} title config and task, else the id
 * @property {number | null} time ms since 1970, null = not known
 * @property {string} facts what is in it, short: "2 seq · 20 frames", "118 of 120 recordings"
 * @property {string[]} details the same in full sentences, for the details part
 * @property {string} error why it cannot be opened, '' = it can
 * @property {string} folder its output folder, '' = not known
 * @property {string} text what the search reads, lower case
 * @property {any} [row] the row of GET /api/runs
 * @property {Night} [night]
 * @property {NightInfo | null} [info]
 */
/** @typedef {{y?: number, m?: number, d?: number, raw: string[]}} DayTerm a day, a month or a year-less day; raw: the words it was read from */
/** @typedef {{days: DayTerm[], words: string[]}} Query */

/** The kinds in the order of their chips. */
export const KINDS = /** @type {{id: Kind, label: string, many: string}[]} */ ([
  { id: 'night', label: 'Night', many: 'Nights' }, { id: 'rehearsal', label: 'Rehearsal', many: 'Rehearsals' }, { id: 'capture', label: 'Capture', many: 'Captures' },
  { id: 'sensors', label: 'Sensor data', many: 'Sensor data' }, { id: 'original', label: 'Original data', many: 'Original data' }]);
const KIND_LABEL = Object.fromEntries(KINDS.map((k) => [k.id, k.label]));
const MONTHS = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];
const MON = MONTHS.map((m) => m[0].toUpperCase() + m.slice(1, 3));
const WEEKDAY = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const two = (/** @type {number} */ n) => String(n).padStart(2, '0');
const count = (/** @type {number} */ n, /** @type {string} */ one, many = `${one}s`) => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`;
/** Folders compare without regard to slashes and case. @param {any} p */
export const folderKey = (p) => String(p || '').replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();

// ------------------------------------------------------------------ entries
/** The time in a run id such as eval_20261205T015619 (UTC, as `created` is written), null = none. @param {string} id @returns {number | null} */
export function timeInId(id) {
  const m = /(?:^|[^0-9])(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d)(?![0-9])/.exec(String(id || ''));
  if (!m) return null;
  const [y, mo, d, hh, mi, ss] = m.slice(1).map(Number);
  const t = Date.UTC(y, mo - 1, d, hh, mi, ss), back = new Date(t);
  return back.getUTCMonth() === mo - 1 && back.getUTCDate() === d && hh < 24 && mi < 60 && ss < 60 ? t : null;
}

/** When a capture was made: `created`, else the time in its id. @param {any} row @returns {number | null} */
export function timeOfRun(row) {
  const t = typeof row.created === 'string' && row.created ? Date.parse(row.created) : NaN;
  return Number.isFinite(t) ? t : timeInId(row.run_id);
}

/** @param {any} row of GET /api/runs @param {string} [root] the folder of the captures, '' = not known @returns {Entry} */
function captureEntry(row, root = '') {
  const id = String(row.run_id), original = row.source_kind === 'original';
  /** @type {Kind} */ const kind = original ? 'original' : row.capture_level === 'sensors' ? 'sensors' : 'capture';
  const config = [row.config_name, original ? '' : row.task_id].filter(Boolean).join(' · ');
  const title = original ? `Original data · ${id.replace(/^original\./, '')}` : config || id;
  const seq = Number.isFinite(row.num_sequences) ? row.num_sequences : null, fr = Number.isFinite(row.num_frames) ? row.num_frames : null;
  const radar = [row.radar_frames_overridden && Number.isInteger(row.radar_frames_per_sensor) ? `radar k=${row.radar_frames_per_sensor}` : '', row.radar_point_filter ? 'radar filter' : ''].filter(Boolean);
  const facts = row.error ? '' : [seq === null ? '' : `${seq.toLocaleString('en-US')} seq`, fr === null ? '' : count(fr, 'frame')].filter(Boolean).join(' · ');
  const details = row.error ? [] : [[original ? 'Original data, read only' : KIND_LABEL[kind], seq === null ? '' : count(seq, 'sequence'), fr === null ? '' : count(fr, 'frame'), ...radar].filter(Boolean).join(' · ')];
  const folder = !original && root && row.storage === 'runs' ? `${root.replace(/[\\/]+$/, '')}${root.includes('\\') && !root.includes('/') ? '\\' : '/'}${id}` : '';
  return { key: id, kind, id, title, time: original ? null : timeOfRun(row), facts, details, error: row.error ? String(row.error) : '', folder, row,
    text: [id, title, row.task_id, KIND_LABEL[kind], folder, ...radar].filter(Boolean).join(' ').toLowerCase() };
}

/** @param {Night} n @param {NightInfo | null} info @param {string} [problem] why there are no numbers of any night @returns {Entry} */
function nightEntry(n, info, problem = '') {
  /** @type {Kind} */ const kind = n.rehearsal ? 'rehearsal' : 'night';
  const i = info || {}, num = (/** @type {any} */ v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
  const done = num(i.evaluated), asked = num(i.recordings), frames = num(i.frames), boxes = num(i.boxes), left = num(i.left_out) || 0, models = (i.models || []).filter(Boolean);
  const unknown = done === null ? i.note || problem : '';
  const facts = done === null ? (unknown ? 'numbers not known' : '') : asked === null ? count(done, 'recording') : `${done.toLocaleString('en-US')} of ${count(asked, 'recording')}`;
  const names = n.names && n.names.length > 1 ? n.names : [];
  const details = [
    [KIND_LABEL[kind], done === null ? '' : `${facts} evaluated`, left ? `${left.toLocaleString('en-US')} left out` : '', frames === null ? '' : count(frames, 'frame'), boxes === null ? '' : count(boxes, 'box', 'boxes')].filter(Boolean).join(' · '),
    unknown,
    models.length ? `${models.length === 1 ? 'Model' : 'Models'}: ${models.join(', ')}` : '',
    names.length ? `Continued: ${names.length} runs wrote these results (${names.join(', ')})` : ''].filter(Boolean);
  const folder = String(i.folder || (n.use && n.use.store) || '');
  return { key: `night:${n.name}`, kind, id: n.name, title: n.config || n.name, time: n.started ? n.started * 1000 : null, facts, details, error: '', folder, night: n, info: info || null,
    text: [n.name, n.config, KIND_LABEL[kind], folder, ...models, ...names].filter(Boolean).join(' ').toLowerCase() };
}

/**
 * Every entry of the menu. Nights that share a results folder (a night that was continued) are one entry, the newest; a night whose folder is in the trash is left out.
 * @param {any[]} runs GET /api/runs @param {Night[]} nights newest first @param {Record<string, NightInfo> | null} infos GET nights, null = the route is not there
 * @param {{root?: string, trashed?: string[], problem?: string}} [o] root: the folder of the captures; trashed: results folders that are in the trash; problem: why the nights have no numbers
 * @returns {Entry[]}
 */
export function runEntries(runs, nights, infos, o = {}) {
  const gone = new Set((o.trashed || []).map(folderKey));
  /** @type {Map<string, Night>} */ const byFolder = new Map();
  /** @type {Entry[]} */ const out = [];
  for (const n of nights || []) {
    const info = (infos && infos[n.name]) || null, f = info && info.shared ? '' : folderKey(info && info.folder);
    if (f && gone.has(f) && (info || {}).evaluated == null) continue;
    const first = f ? byFolder.get(f) : undefined;
    if (first) { (first.names ||= [first.name]).push(n.name); continue; }
    const own = { ...n, names: undefined };
    if (f) byFolder.set(f, own);
    out.push(nightEntry(own, info, o.problem));
  }
  // the names of a continued night are known only after the loop
  return [...out.map((e) => (e.night && e.night.names ? nightEntry(e.night, e.info || null, o.problem) : e)), ...(runs || []).map((r) => captureEntry(r, o.root))];
}

// ------------------------------------------------------------------ search
/** @param {string} w @returns {number} 1-12, 0 = no month */
function monthOf(w) {
  const t = w.replace(/\.$/, '');
  if (t.length < 3 || !/^[a-z]+$/.test(t)) return 0;
  return MONTHS.findIndex((m) => m.startsWith(t) || (t === 'sept' && m === 'september')) + 1;
}
/** @param {string} w @returns {number} 1-31, 0 = no day of a month */
function dayOf(w) {
  const m = /^(\d{1,2})(?:\.|st|nd|rd|th)?$/.exec(w), d = m ? Number(m[1]) : 0;
  return d >= 1 && d <= 31 ? d : 0;
}
const yearOf = (/** @type {string | undefined} */ w) => (w && /^(19|20)\d\d$/.test(w) ? Number(w) : 0);

/**
 * What the search field asks for. Days: today, yesterday, 2026-12-31, 2026-12, 20261231, 31.12. / 31.12.2026 / 31/12, "31 dec", "dec 31", "december", "dec 2026".
 * Every other word must be part of the id, the config, the kind, the folder or a model name.
 * @param {string} text @param {number} [now] ms @returns {Query}
 */
export function parseQuery(text, now = Date.now()) {
  const tok = String(text || '').toLowerCase().split(/[\s,;]+/).filter(Boolean);
  /** @type {Query} */ const q = { days: [], words: [] };
  const day = (/** @type {number} */ back, /** @type {string} */ raw) => { const d = new Date(now); d.setDate(d.getDate() - back); q.days.push({ y: d.getFullYear(), m: d.getMonth() + 1, d: d.getDate(), raw: [raw] }); };
  for (let i = 0; i < tok.length; i++) {
    const w = tok[i], next = tok[i + 1], after = tok[i + 2];
    /** @type {RegExpExecArray | null} */ let m;
    if (w === 'today') day(0, w);
    else if (w === 'yesterday') day(1, w);
    else if ((m = /^(\d{4})-(\d{1,2})(?:-(\d{1,2}))?$/.exec(w)) && Number(m[2]) >= 1 && Number(m[2]) <= 12) q.days.push({ y: Number(m[1]), m: Number(m[2]), ...(m[3] ? { d: Number(m[3]) } : {}), raw: [w] });
    else if ((m = /^((?:19|20)\d\d)(\d\d)(\d\d)$/.exec(w)) && Number(m[2]) >= 1 && Number(m[2]) <= 12 && Number(m[3]) >= 1 && Number(m[3]) <= 31) q.days.push({ y: Number(m[1]), m: Number(m[2]), d: Number(m[3]), raw: [w] });
    else if ((m = /^(\d{1,2})[./](\d{1,2})(?:[./]((?:19|20)\d\d)?)?$/.exec(w)) && dayOf(m[1]) && Number(m[2]) >= 1 && Number(m[2]) <= 12) q.days.push({ d: Number(m[1]), m: Number(m[2]), ...(m[3] ? { y: Number(m[3]) } : {}), raw: [w] });
    else if (dayOf(w) && next && monthOf(next)) {
      const y = yearOf(after);
      q.days.push({ d: dayOf(w), m: monthOf(next), ...(y ? { y } : {}), raw: tok.slice(i, i + (y ? 3 : 2)) });
      i += y ? 2 : 1;
    } else if (monthOf(w)) {
      const d = next ? dayOf(next) : 0, y = yearOf(d ? after : next);
      q.days.push({ m: monthOf(w), ...(d ? { d } : {}), ...(y ? { y } : {}), raw: tok.slice(i, i + 1 + (d ? 1 : 0) + (y ? 1 : 0)) });
      i += (d ? 1 : 0) + (y ? 1 : 0);
    } else q.words.push(w);
  }
  return q;
}

/** A day asked for is the day of the entry, or its words are part of its names (a config may be called "dec…"). @param {Entry} e @param {Query} q */
export function matches(e, q) {
  if (!q.words.every((w) => e.text.includes(w))) return false;
  if (!q.days.length) return true;
  const d = e.time === null ? null : new Date(e.time);
  return q.days.every((t) => (d !== null && (t.y === undefined || t.y === d.getFullYear()) && (t.m === undefined || t.m === d.getMonth() + 1) && (t.d === undefined || t.d === d.getDate()))
    || t.raw.every((w) => e.text.includes(w)));
}

/** @param {Entry[]} entries @param {Query} q @param {Kind | ''} [kind] '' = every kind @returns {Entry[]} */
export function filterEntries(entries, q, kind = '') {
  return entries.filter((e) => (!kind || e.kind === kind) && matches(e, q));
}

/** The chips: the kinds that are there, with how many entries the search leaves of each. @param {Entry[]} all @param {Query} q @returns {{id: Kind | '', label: string, n: number}[]} */
export function kindChips(all, q) {
  const found = all.filter((e) => matches(e, q));
  const chips = KINDS.filter((k) => all.some((e) => e.kind === k.id)).map((k) => ({ id: /** @type {Kind | ''} */ (k.id), label: k.many, n: found.filter((e) => e.kind === k.id).length }));
  return chips.length > 1 ? [{ id: '', label: 'All', n: found.length }, ...chips] : [];
}

/** By time; what has no date comes last in both orders, original data at the very end. @param {Entry[]} entries @param {'new' | 'old'} [order] @returns {Entry[]} */
export function sortEntries(entries, order = 'new') {
  const rank = (/** @type {Entry} */ e) => (e.time !== null ? 0 : e.kind === 'original' ? 2 : 1);
  return entries.slice().sort((a, b) => rank(a) - rank(b) || (a.time !== null && b.time !== null && a.time !== b.time ? (order === 'new' ? b.time - a.time : a.time - b.time) : 0)
    || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
}

// ------------------------------------------------------------------ words for dates
const dayKey = (/** @type {Date} */ d) => `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`;

/** "Today", "Yesterday", "Thu 31 Dec", with the year when it is another one. @param {number} t ms @param {number} [now] ms */
export function dayLabel(t, now = Date.now()) {
  const d = new Date(t), n = new Date(now), y = new Date(now);
  y.setDate(y.getDate() - 1);
  if (dayKey(d) === dayKey(n)) return 'Today';
  if (dayKey(d) === dayKey(y)) return 'Yesterday';
  return `${WEEKDAY[d.getDay()]} ${d.getDate()} ${MON[d.getMonth()]}${d.getFullYear() === n.getFullYear() ? '' : ` ${d.getFullYear()}`}`;
}

/** "17:58" @param {number} t ms */
export const timeLabel = (t) => { const d = new Date(t); return `${two(d.getHours())}:${two(d.getMinutes())}`; };

/** The full local time, for a tooltip and the details: "2026-12-31 17:58". @param {number} t ms */
export const whenLabel = (t) => `${dayKey(new Date(t))} ${timeLabel(t)}`;

/** The entries in groups by day, in the order given. @param {Entry[]} sorted @param {number} [now] @returns {{label: string, entries: Entry[]}[]} */
export function groupByDay(sorted, now = Date.now()) {
  /** @type {{label: string, entries: Entry[]}[]} */ const out = [];
  for (const e of sorted) {
    const label = e.time !== null ? dayLabel(e.time, now) : e.kind === 'original' ? 'Original data' : 'No date';
    const last = out[out.length - 1];
    if (last && last.label === label) last.entries.push(e); else out.push({ label, entries: [e] });
  }
  return out;
}

/** What the button in the top bar says for the run on screen. @param {Entry | undefined} e @param {string | null} run the id when the list does not have it @param {number} [now] */
export function buttonLabel(e, run, now = Date.now()) {
  if (!e) return run || 'No run';
  if (e.time === null) return e.title;
  const d = new Date(e.time), day = dayLabel(e.time, now);
  return `${day === 'Today' || day === 'Yesterday' ? day : `${d.getDate()} ${MON[d.getMonth()]}${d.getFullYear() === new Date(now).getFullYear() ? '' : ` ${d.getFullYear()}`}`} ${timeLabel(e.time)} · ${e.title}`;
}

// ------------------------------------------------------------------ keyboard
/** The entry the arrow keys go to; stops at both ends. @param {string[]} keys as listed @param {string} active '' = none @param {number} delta ±1, ±Infinity = the ends @returns {string} */
export function moveActive(keys, active, delta) {
  if (!keys.length) return '';
  const at = keys.indexOf(active);
  if (delta === Infinity) return keys[keys.length - 1];
  if (delta === -Infinity) return keys[0];
  return keys[Math.max(0, Math.min(keys.length - 1, at < 0 ? (delta > 0 ? 0 : keys.length - 1) : at + delta))];
}

// ------------------------------------------------------------------ delete
/**
 * May this entry go to the trash from here? ``why``: the reason to show when not ('' = say nothing: it is never offered).
 * @param {Entry} e
 * @param {{onScreen: (string | null)[], storage: Map<string, {protected: string[], bytes: number | null}> | null, storageOn: boolean, nightsOn: boolean}} s
 * onScreen: run A and B; storage: the scanned captures, null = not scanned; storageOn / nightsOn: the routes answer
 * @returns {{ok: boolean, why: string}}
 */
export function deletable(e, s) {
  if (e.kind === 'original') return { ok: false, why: '' };
  if (e.night) {
    if (!s.nightsOn || !e.info) return { ok: false, why: '' };
    if (!e.info.can_delete) return { ok: false, why: e.info.why ? `Cannot be deleted here: ${e.info.why}` : '' };
    return { ok: true, why: '' };
  }
  if (!s.storageOn || !e.row || e.row.storage !== 'runs') return { ok: false, why: '' };
  if (s.onScreen.includes(e.id)) return { ok: false, why: 'It is on screen now: choose another run to delete this one.' };
  const known = s.storage ? s.storage.get(e.id) : undefined;
  if (known && known.protected.length) return { ok: false, why: `Cannot be deleted: it is ${known.protected.join('; ')}` };
  return { ok: true, why: '' };
}

/** @param {any} n bytes */
function sizeWords(n) {
  if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) return '';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0, x = n;
  while (x >= 1000 && i < u.length - 1) { x /= 1000; i++; }
  return `${i === 0 ? x : x >= 100 ? x.toFixed(0) : x.toFixed(1)} ${u[i]}`;
}

/**
 * The confirmation before an entry goes to the trash.
 * @param {Entry} e @param {{bytes?: number | null, complete?: boolean, folder?: string}} [m] what was measured; bytes null = not measured
 * @param {number} [now]
 * @returns {{title: string, name: string, lines: string[], folder: string, ok: string}}
 */
export function deleteWords(e, m = {}, now = Date.now()) {
  const night = !!e.night, size = sizeWords(m.bytes), names = (night && e.night && e.night.names) || [];
  const name = `${e.time === null ? '' : `${dayLabel(e.time, now)} ${timeLabel(e.time)} · `}${e.title}`;
  return {
    title: night ? `Delete the results of this ${e.kind === 'rehearsal' ? 'rehearsal' : 'night'}?` : 'Delete this capture?',
    name,
    lines: [
      e.kind === 'rehearsal' ? `Everything this rehearsal made goes to the trash: boxes, matches, tables and its own scene facts${e.facts ? ` (${e.facts})` : ''}. The results of your nights, the original data and the log in Run Control stay.`
        : night ? `Its results folder goes to the trash: the boxes of the model, the matches and the tables${e.facts ? ` (${e.facts})` : ''}. The scene facts, the original data and the log in Run Control stay.`
        : `Its folder goes to the trash${e.facts ? ` (${e.facts})` : ''}. Original data is not touched.`,
      names.length > 1 ? `${names.length} runs wrote to this folder (${names.join(', ')}): the results of all of them go.` : '',
      size ? `Size: ${size}${m.complete === false ? ' or more (not everything could be measured)' : ''}.` : 'Size: not measured yet (Storage page, Scan now).',
      'You can restore it on the Storage page until the trash is emptied.'].filter(Boolean),
    folder: m.folder || e.folder,
    ok: `Move to trash${size ? `, ${size}` : ''}`,
  };
}

/**
 * May this entry be ticked to delete several at once? Captures only: the results of a night are hours of GPU work and go one by one.
 * @param {Entry} e @param {Parameters<typeof deletable>[1]} s @returns {{ok: boolean, why: string}}
 */
export function pickable(e, s) {
  if (e.night) return { ok: false, why: 'The results of a night are deleted one by one, in its details (›)' };
  const d = deletable(e, s);
  return d.ok ? d : { ok: false, why: d.why || (e.kind === 'original' ? 'Original data is never deleted' : 'It cannot be deleted here') };
}

/** Number and size of the ticked captures, "3 captures, 4.1 GB". @param {Entry[]} list @param {Map<string, {bytes: number | null}> | null} sizes the scanned ones */
export function pickedWords(list, sizes) {
  const known = list.map((e) => { const x = sizes && sizes.get(e.id); return x ? x.bytes : null; });
  const sum = known.reduce((/** @type {number} */ a, b) => a + (b || 0), 0), all = known.every((b) => b !== null);
  const n = `${list.length.toLocaleString('en-US')} ${list.length === 1 ? 'capture' : 'captures'}`;
  return !list.length ? 'Tick what should go' : sum ? `${n}, ${sizeWords(sum)}${all ? '' : ' or more'}` : `${n}, size not measured`;
}

// ------------------------------------------------------------------ play
/** The recordings with results of one model run. @param {any} catalogue GET result_layers/catalogue @param {string} layer the id of its match set @returns {string[]} */
export const recordingsOf = (catalogue, layer) => ((catalogue && catalogue.recordings) || [])
  .filter((/** @type {any} */ r) => r.layers && r.layers[layer] > 0).map((/** @type {any} */ r) => String(r.recording_key));

/**
 * The recording the player starts with for the results of one model run: the one with most evaluated frames (the first by key among equals).
 * @param {any} catalogue GET result_layers/catalogue @param {string} layer the id of its match set
 * @returns {{recording: string, n: number, why: ''} | {recording: '', n: 0, why: string}} n: recordings with results; why: the reason when there is none
 */
export function firstRecording(catalogue, layer) {
  const none = (/** @type {string} */ why) => /** @type {{recording: '', n: 0, why: string}} */ ({ recording: '', n: 0, why });
  const model = ((catalogue && catalogue.models) || []).find((/** @type {any} */ m) => m.id === layer);
  if (!model) return none('its results are not in the list of models of this store');
  if (model.state !== 'ready') return none('its boxes are in the store, but not matched with the labels yet. Open the Scorecard: it says what is left to do');
  const have = ((catalogue && catalogue.recordings) || []).filter((/** @type {any} */ r) => r.layers && r.layers[layer] > 0)
    .sort((/** @type {any} */ a, /** @type {any} */ b) => b.layers[layer] - a.layers[layer] || (a.recording_key < b.recording_key ? -1 : 1));
  return have.length ? { recording: String(have[0].recording_key), n: have.length, why: '' } : none('no recording was evaluated in this run');
}
