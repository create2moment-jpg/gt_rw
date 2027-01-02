// @ts-check
/**
 * Page "Head in training": which lines each picture draws, and the signs of a broken training.
 * Input: one training from /api/x/headstats/runs/<id>. No DOM here (tests/frontend/test_head_training.js).
 */

/** @typedef {{name: string, values: Array<number | null>, x?: number[], dash?: number[], hue?: number, key?: string}} Line */
/** @typedef {{id: string, title: string, read: string, x: number[], series: Line[], log?: boolean, yMin?: number, yMax?: number, percent?: boolean, refLines?: any[]}} Picture */

/** @param {any} v */
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

/** @param {any} t @param {'look' | 'all'} kind @param {string} name @returns {Array<number | null> | null} */
export const values = (t, kind, name) => { const s = t[kind].series[name]; return s && s.v.some(isNum) ? s.v : null; };

/** Mean over a part of the training, every label weighing the same; null = nothing measured there.
 * @param {any} t @param {'look' | 'all'} kind @param {string} name @param {number} [from] @param {number} [to] */
export function mean(t, kind, name, from = 2 / 3, to = 1) {
  const s = t[kind].series[name];
  if (!s) return null;
  const n = s.v.length, a = Math.min(n - 1, Math.floor(n * from)), b = Math.max(a + 1, Math.ceil(n * to));
  let sum = 0, count = 0;
  for (let i = a; i < b; i++) if (isNum(s.v[i])) { sum += s.v[i] * s.n[i]; count += s.n[i]; }
  return count > 0 ? sum / count : null;
}

/** @param {any} t @param {'look' | 'all'} kind @param {string} head names that start with this */
export const names = (t, kind, head) => Object.keys(t[kind].series).filter((k) => k.startsWith(head));

/** Losses are called "<task>/d<layer>[_dn]_loss_<what>". @param {any} t */
export function losses(t) {
  return names(t, 'all', 'loss/').flatMap((k) => {
    const m = /(?:^|\/)d(\d+)(_dn)?_loss_(.+)$/.exec(k.slice(5));
    return m ? [{ key: k, name: k.slice(5), layer: Number(m[1]), denoise: !!m[2], what: m[3] }] : [];
  });
}

/** Sum of several columns; a gap in one is a gap in the sum. @param {any} t @param {string[]} keys */
function total(t, keys) {
  return t.all.x.map((/** @type {number} */ _, /** @type {number} */ i) => {
    const v = keys.map((k) => t.all.series[k].v[i]);
    return v.every(isNum) ? v.reduce((a, b) => a + b, 0) : null;
  });
}

/** Parts of the head over all layers together. @param {any} t @param {string} head 'move/' or 'grad/' */
export function parts(t, head) {
  return [...new Set(names(t, head === 'move/' ? 'look' : 'all', head).map((k) => k.slice(head.length).replace(/ \d+$/, '')))];
}

const pct = { yMin: 0, yMax: 1, percent: true };

/** The pictures, the most useful first; one without data is left out. @param {any} t @returns {Picture[]} */
export function pictures(t) {
  const x = t.look.x, last = Math.max(0, (t.meta.layers || 1) - 1);
  /** Lines that share a hue are one thing at two places (first and last layer): dashed and solid. @param {Array<[string, string, number, number[]?]>} list @returns {Line[]} */
  const look = (list) => list.flatMap(([k, name, hue, dash]) => { const v = values(t, 'look', k); return v ? [{ name, values: v, hue, dash }] : []; });
  const ls = losses(t);
  const sumOf = (/** @type {number} */ layer, /** @type {boolean} */ dn) => total(t, ls.filter((l) => l.layer === layer && l.denoise === dn).map((l) => l.key));
  const lossLines = ls.length ? [{ name: 'labels, first layer', values: sumOf(0, false), hue: 0, dash: [5, 3] }, { name: 'labels, last layer', values: sumOf(last, false), hue: 0 },
    ...(ls.some((l) => l.denoise) ? [{ name: 'denoising, first layer', values: sumOf(0, true), hue: 1, dash: [5, 3] }, { name: 'denoising, last layer', values: sumOf(last, true), hue: 1 }] : [])] : [];
  const moves = parts(t, 'move/').flatMap((p) => {
    const keys = names(t, 'look', 'move/').filter((k) => k.slice(5).replace(/ \d+$/, '') === p);
    const v = x.map((/** @type {number} */ _, /** @type {number} */ i) => { const a = keys.map((k) => t.look.series[k].v[i]).filter(isNum); return a.length ? Math.max(...a) : null; });
    return v.some(isNum) && p !== 'loss weights' ? [{ name: p, values: v }] : [];
  });
  const sensors = [...new Set([...names(t, 'look', 'sensor/'), ...names(t, 'look', 'weight/')].map((k) => k.split('/')[1]))];
  const how = names(t, 'look', 'weight/').length ? 'weight' : 'sensor';
  /** @type {Picture[]} */
  const all = [
    { id: 'found', title: 'Does it find the objects?', x, ...pct,
      read: `Share of labels whose matched box has the right class, lies within 2 m and scores over ${t.meta.limit}. "Seen before": a running track was already within 2 m.`,
      series: look([['found/all', 'all labels', 0], ['found/new', 'newly seen', 1], ['found/known', 'seen before', 2]]) },
    { id: 'loss', title: 'Loss before any weight', x: t.all.x, log: true, series: lossLines,
      read: 'The last layer should lie below the first: then the extra layers help.' },
    { id: 'error', title: 'Distance to the label, layer by layer', x, yMin: 0,
      read: 'Mean metres between a label and the box that won it in that layer, at most 20. The last layer should be closest. Each layer may have another winner; the start lines are split by kind of query.',
      series: look([['start_m/learned', 'start, learned query', 1, [2, 3]], ['start_m/tracked', 'start, tracked query', 2, [2, 3]], ['error_m/layer0', 'after the first layer', 0, [5, 3]], [`error_m/layer${last}`, 'after the last layer', 0]]) },
    { id: 'who', title: 'Who gets the labels: tracked or learned queries?', x, ...pct,
      read: 'Share of labels won by running tracks. Near the dashed line: they win by themselves. Far above it: only because the matching favours them. For newly seen objects it should be low. Frames before the first track are left out.',
      series: look([['who/tracked', 'all labels', 0], ['who_free/tracked', 'without the advantage', 0, [5, 3]], ['who_new/tracked', 'newly seen objects', 1], ['who_known/tracked', 'seen before', 2], ['who/candidate', 'memory slots without a track', 3, [2, 3]]]) },
    { id: 'move', title: 'How far do the weights move per step?', x, log: true, series: moves,
      read: 'Change of a part in one update, compared with its size; the strongest layer counts. 0.0001 to 0.01 is usual; a part far below the others is hardly trained.' },
    { id: 'sensor', title: how === 'weight' ? 'Attention on each sensor' : 'Which sensor changes the query?', x,
      read: how === 'weight' ? 'Share of the attention weight, first and last layer.' : 'Share of the change made by the cross attention, first and last layer. Together 100 %; below 0 a sensor works against the others.', percent: true,
      series: look(sensors.flatMap((s, i) => /** @type {Array<[string, string, number, number[]?]>} */ ([[`${how}/${s}/layer0`, `${s}, first layer`, i, [5, 3]], ...(last ? [[`${how}/${s}/layer${last}`, `${s}, last layer`, i]] : [])]))) },
    { id: 'aim', title: 'Does it look at the object?', x, ...pct, series: look([['on_object/layer0', 'first layer', 0, [5, 3]], [`on_object/layer${last}`, 'last layer', 0]]),
      read: 'Share of labels where at least one sampling point of the winning query lies on the object (0.5 m margin).' },
    { id: 'denoise', title: 'Denoising: back to the object?', x, yMin: 0, series: look([['denoise_m/start', 'noisy start', 1, [2, 3]], ['denoise_m/layer0', 'after the first layer', 0, [5, 3]], [`denoise_m/layer${last}`, 'after the last layer', 0]]),
      read: 'Metres to the object for queries that start beside a label on purpose. The last layer must lie clearly below the start.' },
    { id: 'score', title: 'Scores: can it tell objects from nothing?', x, ...pct, series: look([['score/winner', 'queries with a label', 0], ['score/rest', 'queries without', 1], ['denoise_score/object', 'denoising, on an object', 0, [5, 3]], ['denoise_score/background', 'denoising, far off', 1, [5, 3]]]),
      read: 'The further the two lines are apart, the better.' },
    { id: 'balance', title: 'Learned loss weights: settled?', x: t.all.x, log: true, refLines: [{ y: 1, label: 'settled' }],
      read: '1 = the weight fits the size of its loss. Above 1: the loss is larger than the weight expects. Below 1: the loss has fallen and the weight lags behind. Last layer only.',
      series: ls.filter((l) => l.layer === last).flatMap((l) => { const v = values(t, 'all', `balance/${l.name}`); return v ? [{ name: `${l.denoise ? 'denoising, ' : ''}${l.what === 'cls' ? 'class' : l.what === 'bbox' ? 'box' : l.what}`, values: v }] : []; }) },
    { id: 'memory', title: 'Tracked queries', x, ...pct, series: look([['memory/used', 'slots in use', 0], ['memory/wins', 'of these: win a label', 2], ['memory/without_support', 'of these: not seen lately', 1], ['both', 'labels with a box of both kinds', 3]]),
      read: 'Slots in use that win nothing are left-overs. Two boxes on one label = a track and a learned query both answer. Frames before the first track are left out.' },
    { id: 'points', title: 'Start points of the learned queries', x, yMin: 0, series: look([['points/moved_m', 'moved since the start, m', 0], ['points/neighbour_m', 'distance to the next point, m', 1]]),
      read: 'Mean over all learned start points. Points that do not move stay where chance put them.' },
    { id: 'lr', title: 'Learning rate', x: t.all.x, yMin: 0, read: 'The plan is made for the full training: a short one usually sees only its rising start.',
      series: t.all.series.lr ? [{ name: 'learning rate', values: t.all.series.lr.v }] : [] },
  ];
  return all.filter((p) => p.series.some((s) => s.values.some(isNum)));
}

/** The solid lines of a second training, dotted in the same colours; its dashed ones would only add noise. @param {Picture} a @param {Picture | undefined} b @param {string} who */
export const overlay = (a, b, who) => (b ? [...a.series, ...b.series.filter((s) => !s.dash).map((s) => ({ ...s, x: b.x, key: s.name, name: `${s.name} (${who})`, dash: [1, 3] }))] : a.series);

/**
 * What looks broken, worst first. Only clear cases: a sign is a reason to look, not a verdict.
 * @param {any} t @returns {Array<{level: 'bad' | 'warn', text: string, see: string}>}
 */
export function signs(t) {
  /** @type {Array<{level: 'bad' | 'warn', text: string, see: string}>} */
  const out = [];
  const say = (/** @type {'bad' | 'warn'} */ level, /** @type {string} */ text, /** @type {string} */ see) => out.push({ level, text, see });
  const m = (/** @type {string} */ n, /** @type {number} */ a = 2 / 3, /** @type {number} */ b = 1) => mean(t, 'look', n, a, b);
  const last = Math.max(0, (t.meta.layers || 1) - 1), enough = (t.meta.looks || 0) >= 9;
  const broken = [...names(t, 'all', 'broken/').filter((k) => (mean(t, 'all', k, 0) || 0) > 0).map((k) => `gradients of ${k.slice(7)}`),
    ...names(t, 'look', 'broken_query/').filter((k) => (m(k, 0) || 0) > 0).map((k) => `output of layer ${Number(k.slice(18)) + 1}`)];
  if (broken.length) say('bad', `Not a number (NaN or infinite) in: ${broken.join(', ')}. The training goes on and hides it.`, 'loss');
  const sum = (/** @type {number} */ a, /** @type {number} */ b) => losses(t).filter((l) => !l.denoise && l.layer === last).reduce((s, l) => s + (mean(t, 'all', l.key, a, b) || 0), 0);
  if (enough && t.all.x.length >= 6 && sum(2 / 3, 1) > 1.15 * sum(0, 1 / 3)) say('bad', 'The loss is higher at the end than at the start: the learning rate may be too large.', 'loss');
  const frozen = Object.entries(t.meta.parts || {}).filter(([k, p]) => p.weights && !p.trained && !/encoder|rest of/.test(k)).map(([k]) => k);
  if (frozen.length) say('warn', `Not trained at all: ${frozen.join(', ')}.`, 'move');
  const clip = mean(t, 'all', 'clipped');
  if (clip !== null && clip > 0.9) say('warn', `${Math.round(clip * 100)} % of the steps are clipped: nearly every gradient is larger than the clip value ${t.meta.clip}.`, 'move');
  if (!enough) return out;
  const fast = [...new Set(names(t, 'look', 'move/').filter((k) => (m(k) || 0) > 0.01).map((k) => k.slice(5).replace(/ \d+$/, '')))].filter((p) => p !== 'loss weights');
  if (fast.length) say('bad', `Changes by more than 1 % in every step: ${fast.join(', ')}. The learning rate is probably too large.`, 'move');
  const away = m('points/outside');
  if (away !== null && away > 0.2) say('bad', `${Math.round(away * 100)} % of the learned start points have left the detection area.`, 'points');
  const how = names(t, 'look', 'weight/').length ? 'weight' : 'sensor';
  for (const s of new Set(names(t, 'look', `${how}/`).map((k) => k.split('/')[1]))) {
    const v = names(t, 'look', `${how}/${s}/`).map((k) => m(k)).filter(isNum);
    if (v.length && v.every((q) => Math.abs(/** @type {number} */ (q)) < 0.05)) say('bad', `The ${s} changes almost nothing (under 5 % in every layer).`, 'sensor');
  }
  const used = m('memory/used'), slots = t.meta.memory || 0;
  if (slots && used === null) say('warn', 'No tracked query was ever alive in the last third: no object is detected strongly enough to be followed, or the memory is emptied every frame.', 'memory');
  const from = m('denoise_m/start'), to = m(`denoise_m/layer${last}`);
  if (from !== null && to !== null && to > 0.95 * from) say('warn', `Denoising does not pull back to the object yet: ${from.toFixed(2)} m at the start, ${to.toFixed(2)} m after the last layer.`, 'denoise');
  const a = m('error_m/layer0'), b = m(`error_m/layer${last}`);
  if (last && a !== null && b !== null && b > 1.02 * a) say('warn', 'The last layer is further from the labels than the first.', 'error');
  return out;
}
