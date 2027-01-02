// @ts-check
/**
 * Metrics for a selection (Query & Cohorts, data source "sensor state"): everything without a DOM. Numbers come from the backend; here they are
 * shown (format, ranges, the answer another distance already gives), and texts and next steps are chosen. Tests: tests/frontend/test_metrics.js.
 */

export const DISTANCES = [0.5, 1, 2, 4];
export const PAGE = 25;
/** Why an object was missed, in the order the module counts. `slot`: colour of PALETTE (sensor_state_model.js), -1 = grey. */
export const WHY = [
  { id: 'score', label: 'score too low', slot: 4, hint: 'The right box exists, but its score is under the limit. A lower score limit finds it.' },
  { id: 'class', label: 'wrong class', slot: 1, hint: 'A box of another class is within 2 m.' },
  { id: 'position', label: 'too far off', slot: 2, hint: 'A box of the same class is within 4 m, but not close enough. It may also belong to a neighbour.' },
  { id: 'nothing', label: 'nothing near', slot: -1, hint: 'No box of the class within 4 m, none of another class within 2 m.' },
];

// ---------------------------------------------------------------------------------------------- numbers

/** @param {number | null | undefined} v @param {number} [digits] */
export function num(v, digits = 2) {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '–';
}

/** A signed difference; what rounds to nothing is "0", without a sign. @param {number | null | undefined} v @param {number} [digits] */
export function signed(v, digits = 2) {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '–';
  const t = Math.abs(v).toFixed(digits);
  return Number(t) === 0 ? '0' : `${v > 0 ? '+' : '−'}${t}`;
}

/** "3 objects", "1 object". @param {number} n @param {string} one @param {string} [many] */
export function count(n, one, many) {
  return `${n.toLocaleString('en-US')} ${n === 1 ? one : many || `${one}s`}`;
}

/** @typedef {{value: number | null, low: number | null, high: number | null}} Ratio */

/** The range "if unknown counted", or '' when unknown facts change nothing. @param {Ratio} r */
export function rangeText(r) {
  if (r.low === null || r.high === null || (r.high - r.low) < 0.005) return '';
  return `${num(r.low)} to ${num(r.high)}`;
}

/** Share of the objects whose membership is unknown. @param {any} a one answer */
export function unknownShare(a) {
  const n = a.counts.labels + a.unknown.labels;
  return n ? a.unknown.labels / n : 0;
}

/**
 * Precision, recall and F1 with their range from counts (METRICS.md section 3). @param {any} c counts @param {boolean} boxes precision is defined
 * @returns {{recall: Ratio, precision: Ratio, f1: Ratio}}
 */
export function ratios(c, boxes) {
  const div = (/** @type {number} */ a, /** @type {number} */ b) => (b > 0 ? a / b : null);
  const none = { value: null, low: null, high: null };
  const { tp, fn, fp, unknown_hits: hu, unknown_misses: mu, unknown_false: fu } = c;
  return {
    recall: { value: div(tp, tp + fn), low: div(tp, tp + fn + mu), high: div(tp + hu, tp + hu + fn) },
    precision: boxes ? { value: div(tp, tp + fp), low: div(tp, tp + fp + fu), high: div(tp + hu, tp + hu + fp) } : none,
    f1: boxes && tp + fn > 0 ? { value: div(2 * tp, 2 * tp + fp + fn), low: div(2 * tp, 2 * tp + fp + fn + fu + mu), high: div(2 * (tp + hu), 2 * (tp + hu) + fp + fn) } : none,
  };
}

/**
 * The answer for one kind of labels: the module gives one per run and kind, never a mix. Without a kind (or when it is not there) the one with
 * the most objects. Three or more runs: `many` is the table of that kind and `pairs` its comparisons, each against the first run.
 * @param {any} doc @param {string} kind
 */
export function forKind(doc, kind) {
  if (!doc || !doc.answers) return doc;
  const size = (/** @type {any} */ a) => a.counts.labels + a.unknown.labels;
  const best = doc.answers.filter((/** @type {any} */ a) => a.run === 0).sort((/** @type {any} */ x, /** @type {any} */ y) => size(y) - size(x))[0];
  const want = doc.answers.some((/** @type {any} */ a) => a.label_kind === kind) ? kind : best ? best.label_kind : null;
  const runs = [...new Set(doc.answers.map((/** @type {any} */ a) => a.run))];
  const answers = runs.map((r) => { const of = doc.answers.filter((/** @type {any} */ a) => a.run === r); return of.find((/** @type {any} */ a) => a.label_kind === want) || of[0]; });
  const tables = doc.relax ? doc.relax.tables : [], table = tables.find((/** @type {any} */ t) => t.label_kind === want) || tables[0];
  if (doc.many) return { ...doc, answers, comparison: undefined, many: doc.many.find((/** @type {any} */ m) => m.label_kind === want) || doc.many[0], pairs: (doc.comparisons || []).filter((/** @type {any} */ c) => c.label_kind === want) };
  const comparison = doc.comparisons ? doc.comparisons.find((/** @type {any} */ c) => c.label_kind === want) || doc.comparisons[0] : doc.comparison;      // one per kind, never a mix
  return { ...doc, answers, comparison, relax: doc.relax ? { ...doc.relax, tables: table ? [table] : [] } : undefined };
}

/** Rows of the table "what changes with the distance". @param {any} doc the module's answer @returns {any[]} */
export function relaxRows(doc) {
  const t = doc && doc.relax && doc.relax.tables && doc.relax.tables[0];
  return t ? t.rows : [];
}

/**
 * The answer at another distance, from the table that came with this one: the main numbers at once. What only a new calculation knows (AP, edge,
 * why missed, groups, errors) is not shown until it is there. Null when the table has no such row, or two runs are compared.
 * @param {any} doc @param {number} distance
 */
export function atDistance(doc, distance) {
  const row = relaxRows(doc).find((r) => r.distance_m === distance && r.available);
  const a = doc && doc.answers && doc.answers[0];
  if (!row || !a || doc.comparison) return null;
  const boxes = a.counts.fp !== null;
  const frames = a.false_boxes.frames;
  const fp = boxes ? row.fp : null;
  const r = ratios(row, boxes);
  return {
    ...doc, partial: true, operating_point: { ...doc.operating_point, distance_m: distance },
    answers: [{
      ...a, ...r, counts: { ...a.counts, tp: row.tp, fn: row.fn, fp, labels: row.labels, unknown_hits: row.unknown_hits, unknown_misses: row.unknown_misses, unknown_false: row.unknown_false },
      false_boxes: { value: fp, high: boxes ? row.fp + row.unknown_false : null, frames, per_100_frames: boxes && frames ? (100 * row.fp) / frames : null },
    }],
  };
}

/** Share of the misses per reason (zero ones left out). @param {any} why why_missed of an answer */
export function whyParts(why) {
  return WHY.map((w) => ({ ...w, n: Number(why[w.id]) || 0 })).filter((w) => w.n).map((w) => ({ ...w, share: w.n / why.missed }));
}

/**
 * The lines of a comparison: value of A and B, difference, which one is better, the paired interval of the difference if there is one.
 * @param {any} row one of comparison.rows @param {any} [cmp] the comparison (adds errors and AP, which exist at the same score limit only)
 */
export function compareLines(row, cmp) {
  const iv = (row.interval && row.interval.interval) || {};
  /** @param {string} key @param {string} label @param {any} d @param {number} digits @param {string} [unit] */
  const line = (key, label, d, digits, unit) => ({ key, label, digits, unit: unit || '', a: d ? d.a : null, b: d ? d.b : null, difference: d ? d.difference : null,
    better: d && d.difference !== null && Number(Math.abs(d.difference).toFixed(digits)) !== 0 ? d.better : 'equal', interval: Array.isArray(iv[key]) ? iv[key] : null, share: !unit && key !== 'fp' });
  const out = [line('precision', 'Precision', row.difference.precision, 2), line('recall', 'Recall', row.difference.recall, 2), line('f1', 'F1', row.difference.f1, 2),
    line('fp', 'False boxes', row.difference.fp, 0)];
  if (cmp) {
    if (cmp.ap && cmp.ap.available && cmp.ap.map) out.push(line('ap', 'AP (mean)', cmp.ap.map, 2));
    const e = cmp.errors_on_common_hits;
    if (e && e.position_error_m) out.push(line('position_error_m', 'Position error', e.position_error_m, 2, 'm'));
  }
  return out;
}

/**
 * The two questions recall mixes: was the object found at all (whatever the class), and did it get the right class. @param {any} a one answer
 * @returns {{found: number | null, right: number | null, onObject: number | null, position: number | null, position90: number | null, n: any} | null} null: an older module, or "any class"
 */
export function detectionOf(a) {
  const d = a && a.detection, p = a && a.errors && a.errors.position_m;
  return d ? { found: d.found_share, right: d.right_class_share, onObject: d.on_object_share, position: p && p.n ? p.median : null, position90: p && p.n ? p.p90 : null, n: d } : null;
}

/** The same for two runs, as lines of the comparison (no interval). @param {any} a @param {any} b */
export function detectionLines(a, b) {
  const x = detectionOf(a), y = detectionOf(b);
  if (!x || !y) return [];
  return /** @type {[string, number | null, number | null][]} */ ([['Object found', x.found, y.found], ['Right class', x.right, y.right]]).map(([label, p, q]) => {
    const d = p === null || q === null ? null : q - p;
    return { key: label, label, digits: 2, unit: '', a: p, b: q, difference: d, better: d === null || Number(Math.abs(d).toFixed(2)) === 0 ? 'equal' : d > 0 ? 'b' : 'a', interval: null, share: true };
  });
}

// ---------------------------------------------------------------------------------------------- the query

/** @param {string} text */
export function isSelect(text) {
  return /^\(*\s*(select|with|from|values)\b/i.test(text.replace(/^(\s*(--[^\n]*(\n|$)|\/\*[\s\S]*?\*\/))+/, '').trimStart());
}

/** Put a condition next to the one that is there. @param {string} text @param {string} more */
export function andText(text, more) {
  const wrap = (/** @type {string} */ t) => (/\bor\b/i.test(t) ? `(${t})` : t);
  return text.trim() ? `${wrap(text.trim())}\nAND ${wrap(more.trim())}` : more.trim();
}

/** Queries that fit what was typed. @param {any[]} list @param {string} find */
export function findQueries(list, find) {
  const words = find.toLowerCase().split(/\s+/).filter(Boolean);
  return list.filter((q) => { const t = `${q.title} ${q.purpose} ${q.name} ${q.text}`.toLowerCase(); return words.every((w) => t.includes(w)); });
}

/** The command that imports the saved boxes of a model into the open store; a results folder needs the store with its scene facts too. @param {any} settings sensor_state.* */
export function importCommand(settings) {
  const own = String((settings && settings.results_folder) || '').trim(), store = String((settings && settings.store_folder) || '').trim();
  return `python -m sensor_state add-run --store "${own || store}"${own ? ` --base "${store}"` : ''} --reader project_parquet --data <folder of the saved predictions> --run-name <name>`;
}

/** A file name from a title. @param {string} title */
export function fileName(title) {
  const n = title.toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g, '').replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  return (/^[0-9]/.test(n) ? `q_${n}` : n).slice(0, 60);
}

/** @param {string} s */
const quote = (s) => `'${s.replace(/'/g, "''")}'`;

/**
 * The filters of the Sensor Player as a condition. @param {{column: string, op: string, value?: string}[]} filters
 * @param {(column: string) => string | undefined} typeOf text | int | real | bool
 */
export function filtersToSql(filters, typeOf) {
  const val = (/** @type {string} */ col, /** @type {string} */ v) => {
    const t = typeOf(col);
    if ((t === 'int' || t === 'real') && v.trim() !== '' && Number.isFinite(Number(v))) return v.trim();
    if (t === 'bool' && /^(true|false)$/i.test(v)) return v.toLowerCase();
    return quote(v);
  };
  /** @type {Record<string, string>} */ const ops = { eq: '=', ne: '<>', lt: '<', le: '<=', gt: '>', ge: '>=' };
  return filters.map((f) => {
    const v = f.value ?? '';
    if (f.op === 'unknown') return `${f.column} IS NULL`;
    if (f.op === 'known') return `${f.column} IS NOT NULL`;
    if (f.op === 'in') return `${f.column} IN (${v.split(',').map((x) => val(f.column, x)).join(', ')})`;
    if (f.op === 'contains') return `contains(lower(${f.column}), ${quote(v.toLowerCase())})`;
    return `${f.column} ${ops[f.op] || '='} ${val(f.column, v)}`;
  }).join('\nAND ');
}

// ---------------------------------------------------------------------------------------------- messages and next steps

/** The words of the command line, in the words of this page. @param {string} text */
export function plain(text) {
  if (/^--where takes a condition/.test(text) || /cannot contain a sub-query/.test(text)) return 'A condition cannot contain a SELECT of its own. Write a complete SELECT instead; its table is then shown.';
  return text.replace(/^error:\s*/, '').replace('the text is not valid SQL here:', 'This is not valid SQL:').replace(/use --score\b/g, 'use the score limit').replace(/--score/g, 'the score limit').replace(/--any-class/g, '"any class"').replace(/--by/g, 'the grouping');
}

/**
 * What to offer when a calculation was refused. `do` is an action of the view.
 * @param {{message?: string, code?: string | null, details?: any}} err @param {string} text the query @param {string[]} [names] of the runs
 * @returns {{message: string, steps: {label: string, do: string, value?: any}[]}}
 */
export function refusal(err, text, names = ['run A', 'run B']) {
  const message = plain(String(err.message || err)), d = err.details || {};
  /** @type {{label: string, do: string, value?: any}[]} */ const steps = [];
  if (err.code === 'distance_missing') {
    if (d.match) for (const m of d.match) steps.push({ label: `Match ${names[m.index]} again with 0.5, 1, 2 and 4 m`, do: 'match', value: { match_set_id: m.match_set_id } });
    else steps.push({ label: 'Match again with 0.5, 1, 2 and 4 m', do: 'match', value: { match_set_id: d.match_set_id } });
    for (const x of d.distances || []) steps.push({ label: `Use ${x} m`, do: 'distance', value: x });
  } else if (err.code === 'ranges_differ') {
    for (const m of d.match || []) steps.push({ label: `Match ${names[m.index]} within ${d.range_text}`, do: 'match', value: { match_set_id: m.match_set_id, to_compare: true, evaluation_range: d.range } });
    const [a, b] = d.ranges || [], several = (d.ranges || []).length > 2;
    if (several) return { message: `These models were judged within different ranges (${d.ranges.map((/** @type {string} */ r, /** @type {number} */ i) => `${names[i]}: ${r}`).join(', ')}), so their numbers cannot be compared yet. All must be matched within ${d.range_text}. `
      + 'That needs no GPU and is only for comparisons: the numbers of each run alone stay as they are.', steps };
    return { message: `These two were judged within different ranges (${names[0]}: ${a}, ${names[1]}: ${b}), so their numbers cannot be compared yet. Both must be matched within ${d.range_text}. `
      + 'That needs no GPU and is only for comparisons: the numbers of each run alone stay as they are.', steps };
  } else if (err.code === 'areas_differ') {
    for (const m of d.match || []) steps.push({ label: `Match ${names[m.index]} again`, do: 'match', value: { match_set_id: m.match_set_id } });
    return { message: `${(d.match || []).map((/** @type {any} */ m) => names[m.index]).join(' and ')} ${(d.match || []).length > 1 ? 'were' : 'was'} matched before ignore areas were left out of every number, so ${names.length > 2 ? 'these models' : 'the two'} cannot be compared yet. Matching again needs no GPU.`, steps };
  } else if (typeof d.lowest_score === 'number') steps.push({ label: `Use ${d.lowest_score}`, do: 'score', value: d.lowest_score });
  else if (err.code === 'timeout') steps.push({ label: 'Try again', do: 'run' }, { label: 'Open the settings', do: 'settings' });
  else if (/a fact per second/.test(message)) {
    return { message: 'This asks for a fact per second, such as "seconds until the roundabout". The store only knows facts per recording, so the approach itself cannot be cut out yet.',
      steps: [{ label: 'Use whole recordings with a roundabout', do: 'text', value: 'on_roundabout' }] };
  } else {
    const m = message.match(/unknown column '([^']+)'(?:; closest: ([^.]+))?/);
    if (m) {
      for (const c of (m[2] || '').split(',').map((x) => x.trim()).filter(Boolean)) {
        steps.push({ label: `Use ${c}`, do: 'text', value: text.replace(new RegExp(`(?<![A-Za-z0-9_])${m[1].replace(/[^A-Za-z0-9_]/g, '\\$&')}(?![A-Za-z0-9_])`, 'g'), c) });
      }
      steps.push({ label: 'Show all facts', do: 'facts' });
      return { message: `There is no fact called "${m[1]}".`, steps };
    }
    steps.push(err.code === 'bad_request' ? { label: 'Show all facts', do: 'facts' } : { label: 'Try again', do: 'run' });
  }
  return { message, steps };
}

const KIND_PART = /^label_kind = '/;

/**
 * Why nothing is selected, and what to leave out. @param {any} doc the answer
 * @returns {{title: string, text: string, without: {part: string, text: string}[]}}
 */
export function emptyReason(doc) {
  const parts = ((doc.selection && doc.selection.parts) || []).map((/** @type {any} */ p) => p.text).filter((/** @type {string} */ t) => !KIND_PART.test(t));
  const never = (doc.scene || []).filter((/** @type {any} */ s) => !KIND_PART.test(s.part) && !s.recordings_true);
  const without = (/** @type {string} */ part) => ({ part, text: parts.filter((/** @type {string} */ t) => t !== part).join('\nAND ') });
  if (never.length) {
    const s = never[0], what = never.map((/** @type {any} */ x) => x.part).join(' or ');
    return { title: `No recording here fits "${what}"`,
      text: `${s.recordings === 1 ? 'The only recording' : `None of the ${s.recordings} recordings`} of this run does${s.recordings_unknown ? `; for ${s.recordings_unknown} the store does not know` : ''}. The query is fine, this data has no such scene.`,
      without: parts.length > never.length ? never.map((/** @type {any} */ x) => without(x.part)) : [] };
  }
  return { title: 'Nothing is selected', text: 'No labelled object and no box fits every part of the condition.', without: parts.length > 1 && parts.length <= 4 ? parts.map(without) : [] };
}

/** Is there really nothing: no object, no box, nothing unknown. @param {any} a one answer */
export function isEmpty(a) {
  return !a.counts.labels && !a.unknown.labels && !a.counts.fp && !a.unknown.false_boxes;
}

/** Notes worth a line, in words of this page; what the page shows elsewhere is left out. @param {any} doc @returns {string[]} */
export function notes(doc) {
  return (doc.messages || []).filter((/** @type {any} */ m) => !/^0 labels:|^precision not defined|^TRY: |mixes scene and object facts|evaluation range unknown|ignore areas (were left out|and count nowhere)|^(run [A-D]: )?(judged within|the evaluation range) /.test(m.text))
    .map((/** @type {any} */ m) => (/pred_heading_to_path_deg/.test(m.text) ? 'The heading of boxes against our path is not stored in this match set, so conditions on it are unknown for boxes. A newer match has it.' : plain(m.text)));
}

/** Why precision is missing: the fact only labels have, or ''. @param {any} doc */
export function labelOnlyFact(doc) {
  for (const m of doc.messages || []) { const x = /^precision not defined: a false box has no (.+)$/.exec(m.text); if (x) return x[1]; }
  return '';
}

/** What a run is called in the menus: its model's name (identity.js labelSets), else its run name, with the matching when there are several of one name. @param {any} m a match set @param {any[]} all */
export function runLabel(m, all) {
  if (m.label) return m.label;
  if (all.filter((x) => x.run_name === m.run_name).length < 2) return m.run_name;
  return `${m.run_name} · ${(m.distances || []).join('/')} m, ${String(m.created_utc || '').slice(5, 16).replace('T', ' ')}`;
}

/** Rows sorted by a column, unknown values last. @param {any[]} rows @param {string} col @param {number} dir 1 or -1 */
export function sortList(rows, col, dir) {
  return rows.slice().sort((x, y) => {
    const a = x[col], b = y[col], na = a === null || a === undefined, nb = b === null || b === undefined;
    if (na || nb) return Number(na) - Number(nb);
    return dir * (typeof a === 'number' ? a - b : String(a).localeCompare(String(b)));
  });
}
