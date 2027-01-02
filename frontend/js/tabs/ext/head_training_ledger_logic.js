// @ts-check
/**
 * Page "Head in training", the ledger part: the sentence that opens each section, the rows of its tables and the lines of
 * its pictures. Input: the answer of /api/x/headstats/runs/<id>/ledger ({ledger} or {ledger: null, why}). No DOM here
 * (tests/frontend/test_head_training_ledger.js).
 */

/** @typedef {{ledger: any, why?: string}} Answer */

export const FEW = 20;
const ORDER = ['manual', 'auto', 'both', 'unknown'];
/** @type {Record<string, string>} */
export const KIND = { manual: 'manual labels', auto: 'automatic labels', both: 'both kinds of label', unknown: 'kind not known' };
/** A line is told apart by its dashes as well as its colour. @type {Record<string, number[] | undefined>} */
const DASH = { manual: undefined, auto: [6, 3], both: [2, 3], unknown: [9, 3, 2, 3] };

/** @param {any} v */
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
/** @param {any} v */
export const kindName = (v) => KIND[v] || String(v);
/** @param {any} v @param {number} [d] */
export const percent = (v, d = 0) => (isNum(v) ? `${(v * 100).toFixed(d)} %` : '—');
/** @param {any} v */
export const number = (v) => (isNum(v) ? String(Number(v.toPrecision(3))) : '—');
/** @param {number} n @param {string} word @param {string} [plural] */
const many = (n, word, plural = `${word}s`) => `${n} ${n === 1 ? word : plural}`;
/** @param {Record<string, any>} kinds */
const ordered = (kinds) => Object.keys(kinds).sort((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b));

/** The start check, the worst first. @param {Answer} a @returns {Array<{level: 'bad' | 'look' | 'info' | 'fine', text: string, fix: string}>} */
export function checkRows(a) {
  const rank = { bad: 0, look: 1, info: 2, fine: 3 };
  return a.ledger ? [...a.ledger.start.checks].sort((p, q) => rank[/** @type {'bad'} */ (p.level)] - rank[/** @type {'bad'} */ (q.level)]) : [];
}

/** Question 1. @param {Array<{level: string}>} signs of the pictures @param {Answer} a @param {number} looks
 * @returns {{level: 'bad' | 'look' | 'fine', text: string}} */
export function trustSentence(signs, a, looks) {
  const rows = checkRows(a);
  const bad = rows.filter((r) => r.level === 'bad').length + signs.filter((s) => s.level === 'bad').length;
  const look = rows.filter((r) => r.level === 'look').length + signs.filter((s) => s.level !== 'bad').length;
  const half = a.ledger ? '' : ' The start check is missing, so this is only half of the answer.';
  if (bad) return { level: 'bad', text: `${many(bad, 'fault')} found${look ? ` and ${many(look, 'point')} to look at` : ''}.${half}` };
  if (look) return { level: 'look', text: `${many(look, 'point')} to look at.${half}` };
  if (looks < 9) return { level: 'look', text: `No known fault found, but only ${many(looks, 'batch', 'batches')} looked at closely: too few to judge.${half}` };
  return { level: a.ledger ? 'fine' : 'look', text: `No known fault found.${half}` };
}

/** Question 2. @param {Answer} a */
export function seenSentence(a) {
  if (!a.ledger) return a.why || 'Nothing is known about the data of this training.';
  const s = a.ledger.seen;
  if (!s.frames) return 'No batch has been recorded yet.';
  const manual = s.kinds.manual;
  const which = manual ? `${percent(manual.frame_share, 1)} of the frames have manual labels`
    : s.kinds.unknown && Object.keys(s.kinds).length === 1 ? 'whether the labels are manual or automatic is not known' : 'no frame has labels that are only manual';
  return `It saw ${many(s.frames, 'frame')} from ${many(s.recordings, 'recording')} in ${many(s.batches, 'batch', 'batches')}; ${which}.`;
}

/** Question 3. @param {Answer} a */
export function learnSentence(a) {
  if (!a.ledger) return 'The pictures show averages. Without a ledger nothing is split by kind of label.';
  const l = a.ledger.learn, { manual, auto } = l.kinds;
  if (l.compare.length) return l.compare[0];
  const names = ordered(l.kinds);
  if (!names.length) return 'No frame with usable values yet.';
  if (manual && auto && (manual.few || auto.few)) {
    return `Too few recordings to compare manual with automatic labels (manual ${manual.recordings}, automatic ${auto.recordings} in the last half; ${FEW} of each are needed).`;
  }
  if (!manual || !auto) return `Only ${names.map(kindName).join(' and ')} seen: manual and automatic labels are not compared.`;
  return 'Manual and automatic labels have too few values to compare.';
}

/** Question 4. @param {number} pictures @param {number} looks */
export function headSentence(pictures, looks) {
  if (!pictures) return 'Nothing has been looked at closely yet.';
  return `${many(pictures, 'picture')} from ${many(looks, 'closely looked-at batch', 'closely looked-at batches')}. They describe the head; they do not judge it.`;
}

const SETTINGS = /** @type {Record<string, string>} */ ({
  seed: 'Seed', data_seed: 'Seed of the data order', lr_now: 'Learning rate at start', lr_peak: 'Planned peak learning rate', warmup_steps: 'Warm-up steps', planned_steps: 'Planned steps',
  epoch_steps: 'Steps per epoch', epoch_batches: 'Batches per epoch', batch: 'Batch size', workers: 'Data loading workers', precision: 'Precision', clip: 'Gradient clip value',
  nan_limit: 'Broken gradients tolerated per epoch', time_limit: 'Time limit set', weight_decay: 'Weight decay', checkpoint: 'Checkpoint', config: 'Config', validation: 'Validation', frozen: 'Parts not trained',
});

/** @param {any} v @param {string} [key] */
function shown(v, key) {
  if (key === 'time_limit' && typeof v === 'boolean') return v ? 'yes' : 'no';
  if (v === null || v === undefined) return 'not recorded';
  if (typeof v === 'boolean') return v ? 'on' : 'off';
  if (Array.isArray(v)) return v.length ? [...v].sort().join(', ') : 'none';
  return String(v);
}

/** What to know first about a training, for the line at the top; null without a ledger. @param {Answer} a @returns {string[][] | null} */
export function startFacts(a) {
  if (!a.ledger) return null;
  const s = a.ledger.start.settings || {};
  return ['seed', 'data_seed', 'batch', 'lr_peak'].map((k) => [SETTINGS[k], shown(s[k], k)]);
}

/** Recorded settings that differ between two trainings; null when one of them has no ledger. @param {Answer} a @param {Answer} b */
export function differences(a, b) {
  if (!a.ledger || !b.ledger) return null;
  const x = a.ledger.start.settings || {}, y = b.ledger.start.settings || {};
  return [...new Set([...Object.keys(x), ...Object.keys(y)])]
    .filter((k) => shown(x[k]) !== shown(y[k]))
    .map((k) => [SETTINGS[k] || k.replaceAll('_', ' '), shown(x[k], k), shown(y[k], k)]);
}

export const SEED_RULE = 'One pair of trainings without a second seed proves nothing: the same settings with another random seed differ too. Run both twice before believing a difference.';

/** Question 5. @param {Answer} a @param {Answer | null} b */
export function differenceSentence(a, b) {
  if (!b) return 'Choose a second training under "Compare with" to see what differs between the two.';
  const d = differences(a, b);
  if (d === null) return 'The settings cannot be compared: one of the two trainings has no ledger.';
  return d.length ? `${many(d.length, 'recorded setting')} differ.`.replace('setting differ.', 'setting differs.') : 'No recorded setting differs.';
}

/** One line per kind of label. @param {any} ledger @param {(k: any) => Array<number | null>} pick */
const kindLines = (ledger, pick) => ordered(ledger.learn.kinds).map((k) => ({ name: kindName(k), values: pick(ledger.learn.kinds[k]), hue: ORDER.indexOf(k), dash: DASH[k] }));

/** The pictures of "what did it see". @param {any} ledger */
export function seenPictures(ledger) {
  const s = ledger.seen;
  const planned = ledger.planned.filter((/** @type {any} */ p) => p.kind && isNum(p.share));
  const all = [
    { id: 'kinds', title: 'Which labels were in the batches?', x: s.x, yMin: 0, yMax: 1, percent: true,
      read: 'Share of the frames per kind of label, over the steps. Dashed horizontal lines: the share the sampler was set to.',
      series: ordered(s.share).map((k) => ({ name: kindName(k), values: s.share[k], hue: ORDER.indexOf(k), dash: DASH[k] })),
      refLines: planned.map((/** @type {any} */ p) => ({ y: p.share, label: `planned ${p.kind}` })) },
    { id: 'wait', title: 'Waiting for data', x: s.x, yMin: 0, yMax: 1, percent: true, read: 'Share of the time in which the training waited for the next batch. High means the data loading sets the speed.',
      series: [{ name: 'waiting', values: s.wait }] },
    { id: 'labels', title: 'Labels per frame', x: s.x, yMin: 0, read: 'Batches with few labels make the logged loss look high.', series: [{ name: 'labels per frame', values: s.labels_per_frame }] },
  ];
  return all.filter((p) => p.series.some((q) => q.values.some(isNum)));
}

/** The pictures of "from whom does it learn". @param {any} ledger */
export function learnPictures(ledger) {
  const x = ledger.learn.x;
  const all = [
    { id: 'kobj', title: 'Loss of the objects, per label', x, log: true, read: 'Class loss of the queries that won a label, divided by the labels. Comparable between frames.',
      series: kindLines(ledger, (k) => k.bins.obj) },
    { id: 'kbg', title: 'Loss of the background, per query', x, log: true, read: 'Class loss of the queries that won no label, divided by their number.', series: kindLines(ledger, (k) => k.bins.bg) },
    { id: 'kfound', title: 'Share of labels found', x, yMin: 0, yMax: 1, percent: true, read: 'Right class, score over 0.3, within 2 m.', series: kindLines(ledger, (k) => k.bins.found) },
    { id: 'kdist', title: 'Distance to the label', x, yMin: 0, read: 'Mean metres between a label and its query, each at most 20.', series: kindLines(ledger, (k) => k.bins.dist) },
  ];
  return all.filter((p) => p.series.some((q) => q.values.some(isNum)));
}

/** Kind of label: frames, recordings and the planned share. @param {any} ledger */
export function kindRows(ledger) {
  return ordered(ledger.seen.kinds).map((k) => {
    const v = ledger.seen.kinds[k], planned = ledger.planned.find((/** @type {any} */ p) => p.kind === k);
    return [kindName(k), String(v.frames), percent(v.frame_share, 1), String(v.recordings), percent(v.recording_share, 1), planned ? percent(planned.share, 1) : '—'];
  });
}

/** @param {any} ledger */
export function factRows(ledger) {
  const s = ledger.seen;
  return /** @type {Array<[string, string]>} */ ([
    ['Frames used / left out', `${s.used} / ${s.left_out}`], ['Frames without a label', String(s.no_labels)], ['Labels', String(s.labels)],
    ['Different frames', String(s.distinct_frames)], ['Of these, seen more than once', String(s.repeated)], ['Time spent waiting for data', percent(s.wait_share, 1)],
  ]);
}

/** The last half, per kind of label. @param {any} ledger */
export function lastRows(ledger) {
  return ordered(ledger.learn.kinds).map((k) => {
    const v = ledger.learn.kinds[k];
    return [kindName(k) + (v.few ? ' (few)' : ''), String(v.recordings), String(v.labels), number(v.last.obj), number(v.last.bg), percent(v.last.found), number(v.last.dist)];
  });
}

/** Objects loss per label and share found by the place in the clip. @param {any} ledger */
export function placeTable(ledger) {
  const names = ordered(ledger.learn.kinds);
  const head = ['Place in clip', ...names.flatMap((k) => [`${kindName(k)}: loss`, 'found', 'frames'])];
  const rows = [];
  for (let i = 0; i < 10; i++) {
    if (!names.some((k) => ledger.learn.kinds[k].place.frames[i])) continue;
    rows.push([i === 9 ? '10 and later' : String(i + 1), ...names.flatMap((k) => {
      const p = ledger.learn.kinds[k].place;
      return [number(p.obj[i]), percent(p.found[i]), String(p.frames[i])];
    })]);
  }
  return { head, rows };
}

/** @param {{lag_s: number | null, se_s: number | null}} lag lag_s null: too few moving objects */
function lagSaid(lag) {
  if (lag.lag_s === null) return 'too few moving objects';
  const size = Math.abs(lag.lag_s);
  if (lag.se_s === null || size < 0.02 || size < 2 * lag.se_s) return 'no lag measurable';
  return `boxes lie ${size.toFixed(2)} s ± ${lag.se_s.toFixed(2)} ${lag.lag_s > 0 ? 'behind' : 'ahead of'} the labels`;
}

/** The time lag per kind, as a sentence and its basis. @param {any} ledger */
export function lagRows(ledger) {
  return ordered(ledger.learn.kinds).flatMap((k) => {
    const lag = ledger.learn.kinds[k].lag;
    if (!lag) return [];
    return [[kindName(k), lagSaid(lag), isNum(lag.offset_m) ? `${lag.offset_m.toFixed(2)} m` : '—', String(lag.labels), String(lag.recordings)]];
  });
}

/** @param {number | null} size */
export const times = (size) => (isNum(size) ? `${number(size)} x usual` : '—');
