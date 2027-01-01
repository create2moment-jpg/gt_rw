// @ts-check
/**
 * Scorecard card "Error while we turn": are the boxes of a model late or early against the labels? Parked vehicles show it, as the time in ms, for every model
 * on the page, one after the other (POST metrics/turning, module command `turning`). Only when asked: it reads every pair of the run.
 * Tests: tests/frontend/test_turning_card.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { SensorStateApi } from './sensor_state_api.js';
import { refusal } from './metrics_logic.js';

const BUSY_MS = 2000;

/** A time with its interval. @param {any} fit @returns {string} */
export function timeText(fit) {
  const s = (/** @type {number} */ v) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(Math.round(v))}`;
  return !fit || fit.ms === null ? '–' : `${s(fit.ms)} ms${fit.interval ? ` (${s(fit.interval[0])} to ${s(fit.interval[1])})` : ''}`;
}

/** What the answer means for one model. @param {any} a @returns {string} */
export function verdictText(a) {
  if (a.verdict === 'too_few') return `Cannot be said: ${a.time.turning_recordings} sequences with turning and parked vehicles, ${a.settings.min_recordings} are needed`;
  if (a.verdict === 'unclear') return 'Cannot be said: the range is too wide';
  if (a.verdict === 'some_recordings') return `Off in ${a.by_recording.off} of ${a.by_recording.measured} sequences, not in all`;
  if (a.verdict === 'position_only') return 'Position drifts, heading does not: no time error';
  return a.verdict === 'time_error' ? `Boxes are ${a.time.ms > 0 ? 'late' : 'early'} against the labels` : `No common time error above ${a.settings.harmless_ms} ms`;
}

/** What to look at next, over all models. @param {any[]} answers @returns {string} */
export function nextLine(answers) {
  const said = answers.filter((a) => ['none', 'time_error', 'some_recordings', 'position_only'].includes(a.verdict)), wrong = said.filter((a) => a.verdict === 'time_error');
  if (!said.length) return '';
  const some = said.filter((a) => a.verdict === 'some_recordings');
  if (some.length && !wrong.length) return 'Play the worst sequences: if all models are off there, look at the labels and the lidar time of these recordings.';
  if (!wrong.length && said.some((a) => a.verdict === 'position_only')) return 'Look at how the model makes its positions (tracking, our own motion), not at its clock.';
  if (!wrong.length) return 'Turning is not where these models lose their hits.';
  const same = wrong.length > 1 && wrong.length === said.length && Math.min(...wrong.map((a) => a.time.interval[1])) >= Math.max(...wrong.map((a) => a.time.interval[0]));
  if (same) return 'All models show the same time: look at the labels and the lidar time first, not at the models.';
  return said.length > 1 ? 'The models differ: the one with the larger time has its own error, in its inputs or its tracking.' : 'One model alone cannot tell if its boxes or the labels are at the wrong time: add a second model.';
}

const range = (/** @type {any} */ b) => (b.to === null ? `${b.from}°/s and more` : `${b.from} to ${b.to}°/s`);

/**
 * @param {{base: string, models: {id: string, name: string}[], kind: string, play?: (id: string, recording: string) => unknown, api?: Pick<SensorStateApi, 'post'>}} o
 *   play: open this recording in the player with this model
 * @returns {{el: HTMLElement, unmount: () => void, run: () => Promise<void>}}
 */
export function createTurningCard(o) {
  const api = o.api || new SensorStateApi(o.base), client = `scorecard_turning_${Math.random().toString(36).slice(2, 10)}`, ctl = new AbortController();
  /** @type {Map<string, {answer: any, why: string}>} */ const got = new Map();
  const body = h('div'), go = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn', type: 'button', onclick: () => { void run(); } }, 'Check'));
  const el = h('section', { class: 'ov-card tc-card' }, h('h3', null, 'Error while we turn'),
    h('p', { class: 'cg-dim' }, 'Parked vehicles stand still. If their boxes drift sideways the faster our car turns, boxes and labels are not from the same moment.'), body, go);

  /** @param {string} id @param {any} each */
  function alone(id, each) {
    const text = `${each.off} of ${each.measured}`, worst = each.worst[0], play = o.play;
    return !worst || !play ? text : h('button', { class: 'btn btn-sm', type: 'button', title: `Play the worst one: ${timeText({ ms: worst.ms })}`, onclick: () => play(id, worst.recording_key) }, `▶ ${text}`);
  }

  function draw() {
    const first = [...got.values()].find((x) => x.answer), bins = first ? first.answer.bins : [], all = [...got.values()].map((x) => x.answer).filter(Boolean);
    clear(body).append(h('div', { class: 'mx-scroll' }, h('table', { class: 'mx-tbl' },
      h('thead', null, h('tr', null, h('th', null, 'model'), h('th', null, 'result'), h('th', { class: 'r', title: 'From the direction of the boxes, with its 95 % range. +: the boxes are late' }, 'time error'),
        h('th', { class: 'r', title: 'The same time from the heading of the boxes, independent of their position. Near the first one: it is a time error. Near 0: only the position is off' }, 'by heading'),
        h('th', { class: 'r', title: 'Sequences with enough turning that are off on their own, and how many have enough turning. Click: play the worst one' }, 'off alone'),
        bins.map((/** @type {any} */ b) => h('th', { class: 'r', title: 'How far a parked vehicle 25 m away is off sideways (+: to the side we turn to), and the share of parked vehicles that were found' }, range(b))))),
      h('tbody', null, o.models.map((m) => {
        const x = got.get(m.id), a = x && x.answer;
        return h('tr', null, h('td', { class: 'cg-name', title: m.name }, m.name), ...(a ? [h('td', null, verdictText(a)), h('td', { class: 'r' }, timeText(a.time)), h('td', { class: 'r' }, timeText(a.heading)), h('td', { class: 'r' }, alone(m.id, a.by_recording)),
          a.bins.map((/** @type {any} */ b) => h('td', { class: 'r', title: `${b.frames} frames, ${b.recordings} sequences${b.spread_m === null ? '' : `. Size without the side: ${b.spread_m.toFixed(2)} m; when this grows and the value does not, the error changes from frame to frame`}` }, b.error_m === null ? '–' : `${b.error_m.toFixed(2)} m`, b.found === null ? '' : h('small', { class: 'cg-dim' }, ` · ${Math.round(100 * b.found)} %`)))]
          : [h('td', { class: 'cg-dim', colspan: String(4 + bins.length) }, x ? x.why : 'Calculating …')]));
      })))), all.length === o.models.length || got.size === o.models.length ? h('p', null, h('b', null, nextLine(all))) : '',
      h('p', { class: 'mx-foot' }, `Columns with °/s: how fast our car turns. Metres: sideways at 25 m; %: parked vehicles found within ${first ? first.answer.settings.found_distance_m : 2} m.`));
  }

  /** @param {string} id */
  async function ask(id) {
    for (;;) {
      try { return { answer: (await api.post('metrics/turning', { runs: [id], label_kind: o.kind, client }, ctl.signal)).answer, why: '' }; } catch (err) {
        if (ctl.signal.aborted || isAbortError(err)) throw err;
        if (/** @type {any} */ (err).code !== 'busy') return { answer: null, why: refusal(/** @type {any} */ (err), '').message };
        await new Promise((done) => setTimeout(done, BUSY_MS));                 // the numbers of the page are calculated first
        if (ctl.signal.aborted) throw err;
      }
    }
  }

  async function run() {
    go.hidden = true;
    got.clear();
    draw();
    for (const m of o.models) {
      try { got.set(m.id, await ask(m.id)); } catch { return; }      // the page was left
      draw();
    }
    go.textContent = 'Check again';
    go.hidden = ![...got.values()].some((x) => !x.answer);
  }
  return { el, run, unmount() { ctl.abort(); void api.post('metrics/cancel', { client }).catch(() => {}); } };
}
