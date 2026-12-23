// @ts-check
/**
 * One identity for a model, used wherever a number about it is shown: what it is called, which checkpoint and config, which data, and how boxes
 * and labels were matched. Parts that are not known are left out, never "unknown". No DOM. Tests: tests/frontend/test_identity.js.
 */
import { checkpointWords, otherFileWords, plainName } from './result_layers_logic.js';

/** @typedef {{dataset_name?: string | null, version?: string | null, sequences?: number | null}} DataFacts */
/** @typedef {{kind?: string, distance_m?: number | null, score_limit?: number | null, any_class?: boolean}} OperatingPoint */

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** "23 Dec 2026" or, with `time`, "23 Dec 2026 21:04" (local time); '' when it is not a time. @param {any} iso @param {boolean} [time] */
export function dateWords(iso, time = false) {
  const d = new Date(typeof iso === 'string' && iso ? iso : NaN);
  if (Number.isNaN(d.getTime())) return '';
  const day = `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
  return time ? `${day} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}` : day;
}

/** Is the name of the model one that says nothing ("night"), so that config and checkpoint stand for it? @param {any} m */
const isGeneric = (m) => plainName(m) !== String(m.name || '').trim();

/**
 * The name of a model in lists: the name given in Storage wins; a name like "night" reads as config and checkpoint. Two imports with one name
 * are told apart by their date, and by the time when the date is the same too.
 * @param {any} m a model of the catalogue @param {any[]} [all] every model of the catalogue
 */
export function modelName(m, all = []) {
  const name = plainName(m), meta = m.meta || {};
  const twins = all.filter((x) => x !== m && plainName(x) === name);
  const bare = ['night', 'run', 'model', 'run_saver', 'try'].includes(name.toLowerCase());   // nothing else is known about it
  if (!twins.length && !bare) return name;
  const day = dateWords(meta.created_utc);
  const sameDay = twins.some((x) => dateWords((x.meta || {}).created_utc) === day);
  const when = dateWords(meta.created_utc, sameDay);
  return when ? `${name} · ${when}` : name;
}

/**
 * The parts of the identity line, in order. @param {any} m a model of the catalogue @param {DataFacts} [facts] @param {OperatingPoint | null} [op]
 * @param {any[]} [all] every model of the catalogue @returns {{label: string, value: string}[]}
 */
export function identityParts(m, facts = {}, op = null, all = []) {
  const meta = m.meta || {}, sha = checkpointWords(meta), config = meta.config_name || '';
  /** @type {[string, string][]} */ const out = [];
  if (isGeneric(m)) {                       // the name is made of config and checkpoint: said once
    out.push(['config', config], ['checkpoint', sha]);
    if (all.some((x) => x !== m && plainName(x) === plainName(m))) out.push(['imported', dateWords(meta.created_utc, true)]);
  } else out.push(['model', modelName(m, all)], ['checkpoint', sha], ['config', config]);
  out.push(['warning', otherFileWords(meta)]);
  const data = [facts.dataset_name || '', facts.version ? `version ${facts.version.slice(0, 8)}` : ''].filter(Boolean).join(', ');
  out.push(['data', data ? `data ${data}` : ''], ['sequences', typeof facts.sequences === 'number' ? `${facts.sequences.toLocaleString('en-US')} sequence${facts.sequences === 1 ? '' : 's'}` : '']);
  if (op) {
    const rule = [typeof op.distance_m === 'number' ? `${op.any_class ? 'any class' : 'same class'} within ${op.distance_m} m` : '',
      typeof op.score_limit === 'number' ? `score >= ${op.score_limit.toFixed(2)}` : ''].filter(Boolean).join(', ');
    out.push(['labels', op.kind ? `${op.kind === 'auto' ? 'automatic' : op.kind} labels` : ''], ['rule', rule]);
  }
  return out.filter(([, value]) => !!value).map(([label, value]) => ({ label, value }));
}

/**
 * "name · checkpoint 0123456789ab · config · data name, version 1a2b3c4d · 340 sequences · automatic labels · same class within 2 m, score >= 0.30"
 * @param {any} m @param {DataFacts} [facts] @param {OperatingPoint | null} [op] @param {any[]} [all]
 */
export function identityText(m, facts = {}, op = null, all = []) {
  const text = identityParts(m, facts, op, all).map((p) => p.value).join(' · ');
  return text || modelName(m, all);
}

/** The model of the catalogue a match set belongs to: by the set, else by the run. @param {any} catalogue @param {{match_set_id?: string, run_id?: string}} set */
export function modelOfSet(catalogue, set) {
  const models = (catalogue && catalogue.models) || [];
  return models.find((/** @type {any} */ m) => m.id === set.match_set_id) || models.find((/** @type {any} */ m) => m.run_id === set.run_id) || null;
}

/**
 * Gives every match set the names the pages use: `label` in the menus (the model's name, with distances and time when one run has several sets)
 * and `who`, the identity line above the numbers. A set whose model the catalogue does not have keeps its own name.
 * @param {any[]} sets @param {any} catalogue
 */
export function labelSets(sets, catalogue) {
  const all = (catalogue && catalogue.models) || [];
  const facts = (catalogue && catalogue.store && catalogue.store.facts) || {};
  for (const set of sets || []) {
    const m = modelOfSet(catalogue, set);
    if (!m) continue;
    const several = sets.filter((x) => x.run_id === set.run_id).length > 1;
    const which = several ? ` · ${(set.distances || []).join('/')} m, ${dateWords(set.created_utc, true)}` : '';
    set.label = `${modelName(m, all)}${which}`;
    set.who = identityText(m, { dataset_name: facts.dataset_name, version: set.dataset_version || catalogue.dataset_version }, null, all);
  }
  return sets;
}
