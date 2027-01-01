// @ts-check
/**
 * Sequence finder, pure logic (no DOM): conditions over what every sequence holds (backend result_layers/sequence_facts.py) and the help to write them.
 *
 *   matches(doc, conds)                 every condition holds; values inside one condition are "or"
 *   find(recordings, conds)             keys of the sequences that match
 *   facets(data, keys, conds)           per field the values to click with the number of sequences each would give, the field's own condition left out
 *   suggest(data, keys, conds, text)    what the typed words can mean ("night", "no rain", "5 pedestrian", "speed under 60"), with counts, best first
 *   startCond(data, keys, field)        the condition a click on a number gives: at least 1 object, or the worst (fullest) tenth for an error of the model (the GT objects)
 *   worst(data, conds, keys)            the sequences with the most errors (GT objects) first, when a condition is about them
 *   add / remove / words                conditions in, out, and as a sentence
 *
 * A value that the data does not have never matches, also not "is not": nothing is claimed about it.
 */

/** @typedef {{id: string, label: string, group: string, kind: 'tags' | 'number', unit?: string, worse?: 'high' | 'low', steps?: number[]}} Field  steps: numbers to click, the list then begins with the highest; worse: an error of the model (backend sequence_errors.py), and which end is bad */
/** @typedef {Record<string, string[] | number>} Doc */
/** @typedef {{state: string, fields: Field[], recordings: Record<string, Doc>}} Data */
/** op 'is' | 'not' with values (tags), 'min' | 'max' with n (numbers). @typedef {{field: string, op: 'is' | 'not' | 'min' | 'max', values?: string[], n?: number}} Cond */
/** @typedef {{cond: Cond, label: string, n: number}} Suggestion */

const isCount = (/** @type {string} */ f) => f.startsWith('objects.');
const isNamed = (/** @type {string} */ f) => isCount(f) || f.startsWith('gt.');      // "at least 5 Pedestrian": the name as it is

/** @param {Doc | undefined} doc @param {Cond} c */
function holds(doc, c) {
  if (!doc) return false;
  const v = doc[c.field];
  if (c.op === 'is' || c.op === 'not') {
    if (!Array.isArray(v)) return c.op === 'not' && c.field === 'place';               // places are flags: none of them set is an answer
    return v.some((x) => (c.values || []).includes(x)) === (c.op === 'is');
  }
  const n = typeof v === 'number' ? v : isCount(c.field) ? 0 : NaN;                    // no object of a class is zero objects
  return c.op === 'min' ? n >= Number(c.n) : n <= Number(c.n);
}

/** @param {Doc | undefined} doc @param {Cond[]} conds */
export const matches = (doc, conds) => !!doc && conds.every((c) => holds(doc, c));

/** @param {Record<string, Doc>} recordings @param {Cond[]} conds @param {string[]} [keys] only these @returns {string[]} */
export const find = (recordings, conds, keys = Object.keys(recordings)) => keys.filter((k) => matches(recordings[k], conds));

/**
 * @param {Data} data @param {string[]} keys the sequences of the run @param {Cond[]} conds
 * @returns {{field: Field, values: {value: string, n: number, on: 'is' | 'not' | ''}[]}[]} numbers have one value '' = sequences with at least one
 */
export function facets(data, keys, conds) {
  return data.fields.map((field) => {
    const own = conds.filter((c) => c.field === field.id), rest = find(data.recordings, conds.filter((c) => c.field !== field.id), keys);
    if (field.steps) {                                            // "20" = at least 20
      const now = own.find((c) => c.op === 'min')?.n;
      return { field, values: field.steps.map((s) => ({ value: String(s), n: find(data.recordings, [{ field: field.id, op: 'min', n: s }], rest).length, on: /** @type {'is' | ''} */ (now === s ? 'is' : '') })).filter((v) => v.on || v.n) };
    }
    if (field.kind === 'number') return { field, values: [{ value: '', n: find(data.recordings, [startCond(data, keys, field)], rest).length, on: /** @type {'is' | ''} */ (own.length ? 'is' : '') }] };
    /** @type {Map<string, number>} */ const count = new Map();
    for (const k of keys) for (const v of /** @type {string[]} */ (data.recordings[k]?.[field.id] || [])) count.set(v, 0);
    for (const k of rest) for (const v of /** @type {string[]} */ (data.recordings[k][field.id] || [])) count.set(v, (count.get(v) || 0) + 1);
    const on = (/** @type {string} */ v) => /** @type {'is' | 'not' | ''} */ (own.find((c) => (c.values || []).includes(v))?.op || '');
    return { field, values: [...count].map(([value, n]) => ({ value, n, on: on(value) })).sort((a, b) => b.n - a.n || a.value.localeCompare(b.value)) };
  }).filter((f) => f.values.length || f.field.steps);             // a number can be typed also where no step fits
}

/** @param {Data} data @param {string[]} keys @param {Field} field @returns {Cond} */
export function startCond(data, keys, field) {
  if (!field.worse && !field.steps) return { field: field.id, op: 'min', n: 1 };
  const v = keys.map((k) => data.recordings[k]?.[field.id]).filter((x) => typeof x === 'number').map(Number).sort((a, b) => a - b), at = Math.floor(v.length / 10);
  if (field.worse === 'low') return { field: field.id, op: 'max', n: v[at] ?? 0 };
  return { field: field.id, op: 'min', n: Math.max(1, v[v.length - 1 - at] ?? 1) };
}

/** @param {Data} data @param {Cond[]} conds @param {string[]} keys */
export function worst(data, conds, keys) {
  const asked = (/** @type {Field} */ x) => conds.some((c) => c.field === x.id), f = data.fields.find((x) => x.worse && asked(x)) || data.fields.find((x) => x.steps && asked(x));
  if (!f) return keys;
  const of = (/** @type {string} */ k) => Number(data.recordings[k]?.[f.id] ?? NaN) * (f.worse === 'low' ? 1 : -1);
  return [...keys].sort((a, b) => of(a) - of(b));
}

/** The condition joined to the others: values of the same field and kind go together, a number replaces the one of the same side. @param {Cond[]} conds @param {Cond} c @returns {Cond[]} */
export function add(conds, c) {
  if (c.op === 'min' || c.op === 'max') return [...conds.filter((x) => !(x.field === c.field && x.op === c.op)), c];
  const out = remove(conds, c), same = out.find((x) => x.field === c.field && x.op === c.op);
  return same ? out.map((x) => (x === same ? { ...x, values: [...(x.values || []), ...(c.values || [])] } : x)) : [...out, c];
}

/** Without these values of the field (tags), or without this limit (numbers). @param {Cond[]} conds @param {Cond} c @returns {Cond[]} */
export function remove(conds, c) {
  if (c.op === 'min' || c.op === 'max') return conds.filter((x) => !(x.field === c.field && x.op === c.op));
  return conds.map((x) => (x.field === c.field && x.values ? { ...x, values: x.values.filter((v) => !(c.values || []).includes(v)) } : x)).filter((x) => !x.values || x.values.length);
}

/** @param {Data} data @param {Cond} c */
export function condWords(data, c) {
  const f = data.fields.find((x) => x.id === c.field), name = f ? f.label : c.field;
  if (c.op === 'is' || c.op === 'not') return `${name} ${c.op === 'is' ? 'is' : 'is not'} ${(c.values || []).join(' or ')}`;
  return `${c.op === 'min' ? 'at least' : 'at most'} ${c.n} ${isNamed(c.field) ? name : `${f?.unit || ''} ${name.toLowerCase()}`}`.replace(/\s+/g, ' ');
}

/** @param {Data} data @param {Cond[]} conds */
export const words = (data, conds) => conds.map((c) => condWords(data, c)).join(', ');

const NOT = new Set(['no', 'not', 'without']), MAX = new Set(['under', 'below', 'max', 'most', '<', '<=']), SKIP = new Set(['at', 'least', 'and', 'with', 'over', 'above', 'min', '>', '>=', 'is', 'than', 'more', 'less', 'the', 'a']);
/** Other words for what the data calls differently. @type {Record<string, string[]>} */
const ALIAS = { turning: ['turns'], rotating: ['turns'], rotation: ['turns'], standing: ['stands'], parked: ['stands'], motorway: ['highway'], autobahn: ['highway'], city: ['urban', 'city'], dark: ['night'], people: ['pedestrian'], person: ['pedestrian'], bike: ['ridable'], bicycle: ['ridable'], cyclist: ['ridable'], motorbike: ['ridable'], motorcycle: ['ridable'], truck: ['large'], bus: ['large'], van: ['large'], lorry: ['large'], positive: ['boxes'], fp: ['false'], fn: ['missed'], misclassified: ['wrong'], clouds: ['cloudy', 'overcast'], cloudy: ['overcast'], sunny: ['clear'], fast: ['speed'], dense: ['once'], crowded: ['once'], busy: ['once'], full: ['once'], labels: ['gt'] };

/** @param {Data} data @param {string[]} keys @param {Cond[]} conds @param {string} text @param {number} [limit] @returns {Suggestion[]} */
export function suggest(data, keys, conds, text, limit = 8) {
  const parts = text.toLowerCase().replace(/not detected|undetected|not found/g, 'missed').replace(/([<>]=?)/g, ' $1 ').split(/[\s,]+/).filter(Boolean);
  const num = parts.map(Number).find((n) => Number.isFinite(n) && n >= 0), negated = parts.some((p) => NOT.has(p)), most = parts.some((p) => MAX.has(p) || p === 'less');
  const said = parts.filter((p) => !NOT.has(p) && !MAX.has(p) && !SKIP.has(p) && !Number.isFinite(Number(p)));
  if (!said.length) return [];
  /** 3 = the word itself, 2 = begins so, 1 = inside, 0 = no. @param {string} name */
  const rank = (name) => {
    const low = name.toLowerCase();
    let worst = 3;
    for (const p of said) {
      const forms = [p, p.replace(/s$/, ''), ...(ALIAS[p] || ALIAS[p.replace(/s$/, '')] || [])].filter((x) => x.length > 0);
      worst = Math.min(worst, Math.max(...forms.map((x) => (low === x || low.split(/\W+/).includes(x) ? 3 : low.split(/\W+/).some((w) => w.startsWith(x)) ? 2 : low.includes(x) ? 1 : 0))));
    }
    return worst;
  };
  /** @type {(Suggestion & {rank: number})[]} */ const out = [];
  const offer = (/** @type {Cond} */ cond, /** @type {number} */ r) => out.push({ cond, label: condWords(data, cond), n: find(data.recordings, add(conds, cond), keys).length, rank: r });
  for (const { field, values } of facets(data, keys, [])) {
    if (field.kind === 'number') {
      const r = rank(field.label);
      if (r) offer(num === undefined && !negated && !most ? startCond(data, keys, field) : { field: field.id, op: most || negated ? 'max' : 'min', n: num ?? 0 }, r + (field.id === 'gt.once' ? 0.1 : 0));          // "20 objects" means a full scene first
      continue;
    }
    for (const v of values) { const r = Math.max(rank(v.value) * 1.1, rank(`${field.label} ${v.value}`)); if (r) offer({ field: field.id, op: negated ? 'not' : 'is', values: [v.value] }, r); }
  }
  return out.sort((a, b) => b.rank - a.rank || Number(b.n > 0) - Number(a.n > 0) || b.n - a.n).slice(0, limit).map(({ cond, label, n }) => ({ cond, label, n }));
}

/** What a sequence is, for its row in the list. @param {Data} data @param {string} key @param {string[]} [errorsToo] fields of the errors and GT objects to name first */
export function rowWords(data, key, errorsToo = []) {
  const d = data.recordings[key] || {}, tags = data.fields.filter((f) => f.kind === 'tags' && f.id !== 'labels').flatMap((f) => /** @type {string[]} */ (d[f.id] || []));
  const objects = data.fields.filter((f) => isCount(f.id) && d[f.id]).sort((a, b) => Number(d[b.id]) - Number(d[a.id])).slice(0, 3).map((f) => `${d[f.id]} ${f.label}`);
  const errors = data.fields.filter((f) => (f.worse || f.steps) && errorsToo.includes(f.id) && typeof d[f.id] === 'number').map((f) => `${d[f.id]}${f.unit || ''} ${f.label}`);
  return [...errors, ...new Set(tags), ...objects].join(' · ');
}

/** Only conditions that make sense, from storage. @param {any} x @returns {Cond[]} */
export function readConds(x) {
  return (Array.isArray(x) ? x : []).filter((c) => c && typeof c.field === 'string' && (['is', 'not'].includes(c.op) ? Array.isArray(c.values) && c.values.every((/** @type {any} */ v) => typeof v === 'string') : ['min', 'max'].includes(c.op) && Number.isFinite(c.n)));
}
