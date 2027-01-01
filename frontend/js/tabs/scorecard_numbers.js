// @ts-check
/**
 * Scorecard, the numbers of one model or of two: how good it is, where it is weak, which class and why missed. Nothing is computed here: the
 * numbers come from `metrics/run`, `metrics/why` and `metrics/weakspots`, as in "Weak spots & queries", and are drawn with its own pieces. With a
 * reference, it is run A and the selected model is run B, so that B − A above zero in recall says the selected model is better. One calculation at a
 * time: every start has a number, and an answer that is not the newest one is dropped; leaving the page stops it.
 */
import { h, clear, isAbortError } from '../core/util.js';
import { segmented } from '../components/ui.js';
import { SensorStateApi } from './ext/sensor_state_api.js';
import { PALETTE, UNKNOWN_COLOR } from './ext/sensor_state_model.js';
import { injectMetricsStyles } from './ext/metrics_style.js';
import { headline, comparisonTable } from './ext/metrics_result.js';
import { forKind, num, refusal, whyParts, count } from './ext/metrics_logic.js';
import { fineOf, groupsOf, whyBody } from './ext/metrics_why_logic.js';
import { theme } from './ext/metrics_charts.js';
import { followMatch, runningMatch } from './ext/metrics_match.js';
import { barShare, changeText, clickStep, costScale, costText, mark, messagesOf, noRowsText, summaryText } from './ext/metrics_weak_logic.js';
import { classCondition, classRows, labelKinds, topWeak } from './scorecard_logic.js';
import { openCohorts } from './scorecard_go.js';
import { SUBCLASS_BUTTON, SUBCLASS_TEXT, isSubclass } from './ext/subclass_fix.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

export const WAITING_TEXT = 'A run is in progress; the numbers wait so that it is not slowed down.';

/** @param {string} title @param {...any} kids */
const card = (title, ...kids) => h('section', { class: 'ov-card' }, h('h3', null, title), kids);

/**
 * @param {{ctx: AppContext, model: string, reference: string | null, kind: string, running: boolean, synthetic: string[], names?: string[],
 *   rematched?: (old: string, made: string) => void, setKind: (k: string) => void, shown: (op: any, kind: string) => void, api?: SensorStateApi}} o model: the selected one; reference: the one it is
 *   compared with; names: in the order of the runs (A, B); running: a command runs, so nothing is calculated unasked; shown: the matching rule of
 *   the numbers, for the identity line
 */
export function createNumbers(o) {
  injectMetricsStyles();
  const { ctx } = o;
  const api = o.api || new SensorStateApi(ctx.client.base || '');
  const me = `scorecard_${Math.random().toString(36).slice(2, 10)}`;
  const clients = [me, `${me}_why`, `${me}_weak`];
  const runs = o.reference ? [o.reference, o.model] : [o.model];
  const sel = runs.length - 1;                                   // the run of the selected model in every answer
  const roles = o.reference ? { a: o.reference, b: o.model } : { a: o.model, b: null };
  const el = h('div', { class: 'ov-numbers', 'aria-live': 'polite' });
  let turn = 0, pending = 0, gone = false;
  /** @type {AbortController | null} */ let ctl = null;

  const note = (/** @type {string} */ text, /** @type {HTMLElement[]} */ ...actions) => h('section', { class: 'ov-card ov-wait', role: 'status' }, h('span', null, text), actions);
  const act = (/** @type {string} */ text, /** @type {() => void} */ fn, primary = false) => h('button', { class: `btn${primary ? ' btn-primary' : ''}`, type: 'button', onclick: fn }, text);

  function cancel() {
    turn++;
    if (ctl) ctl.abort();
    if (pending) for (const client of clients) api.post('metrics/cancel', { client }).catch(() => {});
    pending = 0;
  }

  function stop() {
    cancel();
    clear(el).append(note('Stopped.', act('Calculate now', () => { run(); }, true)));
  }

  async function run() {
    const my = ++turn;
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    pending = 1;
    clear(el).append(note('Calculating …', act('Stop', stop)));
    let got;
    try {
      got = await api.post('metrics/run', { text: '', runs, score: null, distance: 2, any_class: false, by: 'class', label_kind: '', sensor_set: '', client: me }, signal);
    } catch (err) {
      if (my !== turn || isAbortError(err)) return;
      pending = 0;
      failed(el, /** @type {any} */ (err), run);
      return;
    }
    if (my !== turn) return;                        // a newer choice is being calculated
    pending = 0;
    const kinds = labelKinds(got.answer);
    const doc = forKind(got.answer, o.kind);
    if (!doc || !doc.answers) { clear(el).append(note('These numbers have no form this page can show.', act('Try again', () => { run(); }))); return; }
    const kind = doc.answers[0].label_kind || '';
    o.shown(doc.operating_point, kind);
    const weak = h('section', { class: 'ov-card ov-weak' }, h('h3', null, o.reference ? 'Where is it weak? Better or worse' : 'Where is it weak?'), h('p', { class: 'ov-dim' }, 'Looking for the situations that cost the most …'));
    const why = h('section', { class: 'ov-card ov-whycard', 'data-kind': kind });
    draw(doc, kinds, kind, got.synthetic || [], weak, why);
    askWhy(why, doc.answers[sel] || doc.answers[0], kind, my, signal);
    askWeak(weak, kinds, kind, my, signal);
  }

  /** @param {HTMLElement} box @param {string[]} kinds @param {string} kind @param {number} my @param {AbortSignal} signal */
  async function askWeak(box, kinds, kind, my, signal) {
    pending++;
    try {
      const w = await api.post('metrics/weakspots', { runs, kind: 'both', top: 3, label_kind: kinds.length > 1 ? kind : '', score: null, distance: 2, sensor_set: '', client: `${me}_weak` }, signal);
      if (my !== turn) return;
      pending--;
      drawWeak(box, w.answer, kind);
    } catch (err) {
      if (my !== turn || isAbortError(err)) return;
      pending--;
      keepTitle(box);
      failed(box, /** @type {any} */ (err), run, false);
    }
  }

  /** The reasons of the misses, asked as the metrics view asks them, so that the counts are the same. @param {HTMLElement} box @param {any} a the selected model's answer @param {string} kind @param {number} my @param {AbortSignal} signal */
  async function askWhy(box, a, kind, my, signal) {
    const w = a.why_missed;
    if (!w || !w.missed) { whyFrame(box, h('p', { class: 'ov-dim' }, 'Nothing was missed.')); return; }
    whyFrame(box, h('p', { class: 'ov-dim', role: 'status' }, 'Calculating …'));
    pending++;
    try {
      const out = await api.post('metrics/why', whyBody({ text: '', runs, score: null, distance: 2, label_kind: kind }, `${me}_why`), signal);
      if (my !== turn) return;
      pending--;
      const fine = out.answer && out.answer.kind === 'why' ? fineOf(out.answer, sel, 'misses') : null;
      // as in the metrics view: the finer split only when it counts the same misses, else the reasons of the numbers above
      drawWhy(box, fine && fine.total === a.counts.fn ? { total: fine.total, parts: groupsOf(fine), fine: true } : { total: w.missed, parts: whyParts(w), fine: false });
    } catch (err) {
      if (my !== turn || isAbortError(err)) return;
      pending--;
      whyFrame(box);
      failed(box, /** @type {any} */ (err), run, false);
    }
  }

  /** @param {HTMLElement} box */
  function keepTitle(box) {
    const title = box.querySelector('h3');
    clear(box);
    if (title) box.append(title);
  }

  /** The selected model by name, on the cards that show one model of two. */
  const whose = () => (o.reference && o.names ? h('p', { class: 'ov-dim ov-whose' }, o.names[sel]) : null);

  /** @param {HTMLElement} box @param {...HTMLElement} kids */
  function whyFrame(box, ...kids) {
    clear(box).append(h('h3', null, 'Why missed'), whose() || '', ...kids);
  }

  /** A refusal of the backend in its own words. @param {HTMLElement} host @param {any} err @param {() => void} again @param {boolean} [whole] */
  function failed(host, err, again, whole = true) {
    const stopped = err && err.code === 'cancelled';
    const { message, steps } = refusal(err, '', o.names && o.names.length === 2 ? o.names : undefined);
    // two models with different evaluation ranges: the way to a comparison is here, not on another page
    const first = err && (err.code === 'ranges_differ' || err.code === 'areas_differ') ? steps.filter((s) => s.do === 'match').map((s, i) => act(s.label, () => { match(s.value); }, !i)) : [];
    const box = note(stopped ? 'Stopped.' : message, ...(first.length ? first : [act('Try again', again)]));
    if (whole) clear(host).append(box); else host.append(box);
  }

  /** Match a model again (within the smaller range for a comparison, or because ignore areas still count), then calculate. @param {any} what */
  async function match(what) {
    cancel();
    const my = turn;
    ctl = new AbortController();
    try {
      const end = await followMatch(api, await api.post('metrics/match', what), (job) => { if (my === turn && job.state === 'running') clear(el).append(h('section', { class: 'ov-card ov-wait', role: 'status' }, runningMatch(api, job))); }, ctl.signal);
      if (my !== turn || !end) return;
      // matched as it is: the model now has another match set, which the page must take; a match only to compare belongs to the old one
      if (end.state === 'done' && !what.to_compare && o.rematched && end.match_set_id) o.rematched(what.match_set_id, end.match_set_id);
      else if (end.state === 'done') run(); else clear(el).append(note(end.message || 'The matching did not finish.', act('Try again', () => { run(); }, true)));
    } catch (err) {
      if (my === turn && !isAbortError(err)) failed(el, /** @type {any} */ (err), run);
    }
  }

  /** A link into the metrics view; with a reference, its lists are those of the selected model. @param {string} kind @param {Partial<Parameters<typeof openCohorts>[1]>} to */
  const open = (kind, to) => openCohorts(ctx, { ...roles, mode: 'query', kind, run: o.reference ? 'b' : 'a', ...to });

  /** @param {any} doc @param {string[]} kinds @param {string} kind @param {string[]} synthetic @param {HTMLElement} weak @param {HTMLElement} why */
  function draw(doc, kinds, kind, synthetic, weak, why) {
    const go = (/** @type {Partial<Parameters<typeof openCohorts>[1]>} */ to) => open(kind, to);
    const view = { doc, synthetic, names: o.names, roles: o.reference ? ['reference', 'selected'] : undefined, kind, by: 'class', list: '', why: '', run: 'a', fine: null, act: {
      list: (/** @type {string} */ list) => go({ list }), match: () => go({}), again: (/** @type {number} */ i) => { match({ match_set_id: runs[i] }); }, text: (/** @type {string} */ text) => go({ text }),
      distance() {}, near() {}, by() {}, open() {} } };
    const switchKind = kinds.length > 1 ? segmented(kinds.map((k) => ({ value: k, label: k === 'auto' ? 'automatic' : k })), kind, o.setKind, 'Which labels') : null;
    const wrong = runs.map((id, i) => ({ id, i })).filter(({ i }) => classRows(doc.answers[i]).some((r) => isSubclass(r.name)));
    clear(el).append(
      ...wrong.map(({ id, i }) => note(`${o.names && o.names.length === 2 ? `${o.names[i]}: ` : ''}${SUBCLASS_TEXT}`, act(SUBCLASS_BUTTON, () => { match({ match_set_id: id }); }, true))),
      h('section', { class: 'ov-card mx-out-ov' }, h('div', { class: 'ov-head-row' }, h('h3', null, 'How good is it?'), h('span', { class: 'spacer' }), switchKind),
        o.reference && doc.comparison ? comparisonTable(view) : headline(view)),
      h('div', { class: 'ov-two' }, weak, h('div', { class: 'ov-col' }, classCard(doc.answers[sel] || doc.answers[0], go), why)));
  }

  /** @param {HTMLElement} box @param {any} doc @param {string} kind */
  function drawWeak(box, doc, kind) {
    keepTitle(box);
    const found = topWeak(doc, 3), d = doc.data;
    // one muted line above the rows; the full texts behind it
    const line = `${d.hint_only ? 'Only a hint: ' : ''}${count(d.recordings, 'recording')}${kind ? `, ${kind === 'auto' ? 'automatic' : kind} labels` : ''}`;
    const texts = [`${o.reference && o.names ? `${o.names[0]}: ` : ''}${summaryText(doc)}`, ...messagesOf(doc).map((/** @type {any} */ m) => m.text)];
    box.append(h('details', { class: 'ov-notes' }, h('summary', null, h('span', null, line), ' ', h('span', { class: 'ov-notes-n' }, `Notes (${texts.length})`)),
      texts.map((t) => h('p', { class: 'ov-note' }, t))));
    if (!found.rows.length) box.append(h('p', { class: 'ov-dim' }, found.kind === 'changed' ? 'No situation is clearly better or worse.' : noRowsText(doc, 'misses')));
    else if (found.kind === 'misses') {
      const scale = costScale(found.rows);
      box.append(h('ol', { class: 'ov-ranks' }, found.rows.map((r) => {
        const m = mark(r.confirmed), click = () => open(kind, clickStep(r, 'misses'));
        return h('li', null, h('button', { type: 'button', class: 'ov-rank', title: `Open ${r.condition} in the metrics view`, onclick: click },
          h('span', { class: 'ov-nr' }, String(r.rank)),
          h('span', { class: 'ov-what' }, h('b', null, r.title), h('span', { class: `wk-bar${r.confirmed ? '' : ' faint'}`, 'aria-hidden': 'true' }, h('i', { style: `width:${Math.round(100 * barShare(r.cost, scale))}%` })),
            h('small', null, `${costText({ ...r, cost_interval: null })} · ${m.sign} ${m.text}`))));
      })));
    } else {
      box.append(h('ol', { class: 'ov-ranks' }, found.rows.map((r) => {
        const c = changeText(r);
        return h('li', null, h('button', { type: 'button', class: 'ov-rank', title: `Open ${r.condition} in the metrics view`, onclick: () => open(kind, { text: r.condition, list: 'misses' }) },
          h('span', { class: `ov-word ${c.what}` }, c.what === 'worse' ? '▲ worse' : '▼ better'), h('span', { class: 'ov-what' }, h('b', null, r.title), h('small', null, c.text))));
      })));
    }
    box.append(h('button', { class: 'mx-link', type: 'button', onclick: () => open(kind, { mode: 'weak' }) }, 'All weak spots'));
  }

  /** @param {any} a the selected model's answer @param {(to: any) => void} go */
  function classCard(a, go) {
    const rows = classRows(a), boxes = a.counts.fp !== null;
    const rate = (/** @type {number | null} */ x) => h('td', { class: 'r' }, x === null ? '–' : [h('span', { class: 'mx-bar', 'aria-hidden': 'true' }, h('i', { style: `width:${100 * x}%` })), num(x)]);
    const n = (/** @type {number | null} */ x) => h('td', { class: 'r' }, x === null ? '–' : x.toLocaleString('en-US'));
    return card('Which class?', whose(), h('div', { class: 'mx-scroll' }, h('table', { class: 'mx-tbl' },
      h('thead', null, h('tr', null, h('th', null, 'class'), [['objects', 'Labelled objects'], ['found', 'Share of the objects with a box at their place, whatever its class'], ['right class', 'Share of the found objects whose box has the right class'],
        ...(boxes ? [['false', 'Boxes of this class that belong to no object of this class']] : []), ['recall', 'Found with the right class, of all objects'], ...(boxes ? [['precision', 'Boxes that are right, of all boxes of this class']] : [])].map(([x, t]) => h('th', { class: 'r', title: t }, x)))),
      h('tbody', null, rows.map((r) => {
        const click = () => go({ text: classCondition(r.name) });
        return h('tr', { class: 'go', tabindex: '0', title: `Open ${classCondition(r.name)} in the metrics view`, onclick: click, onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') click(); } },
          h('td', null, r.name), n(r.objects), rate(r.seen), rate(r.right), boxes ? n(r.false) : null, rate(r.recall), boxes ? rate(r.precision) : null);
      })))));
  }

  /** @param {HTMLElement} box @param {{total: number, parts: {id: string, label: string, hint: string, slot: number, n: number, share: number}[], fine: boolean}} why */
  function drawWhy(box, { total, parts, fine }) {
    const th = theme();
    const color = (/** @type {number} */ slot) => `--c:${slot < 0 ? UNKNOWN_COLOR[th] : PALETTE[th][slot]}`;
    const click = (/** @type {string} */ id) => () => open(box.dataset.kind || '', { list: 'misses', why: fine ? id : '' });
    whyFrame(box, h('p', { class: 'ov-dim' }, `${count(total, 'object')}, each counted once`),
      h('div', { class: 'mx-why' }, parts.map((p) => h('button', { type: 'button', style: `${color(p.slot)};flex:${p.share} 1 0`, title: `${p.n} ${p.label}: ${p.hint}`, 'aria-label': `${p.n} ${p.label}`, onclick: click(p.id) }))),
      h('div', { class: 'mx-keys' }, parts.map((p) => h('button', { type: 'button', style: color(p.slot), title: p.hint, onclick: click(p.id) }, h('i', null), h('b', null, String(p.n)), p.label))));
  }

  if (o.running) clear(el).append(note(WAITING_TEXT, act('Calculate now', () => { run(); }, true)));
  else run();
  return { el, unmount() { if (gone) return; gone = true; cancel(); } };
}
