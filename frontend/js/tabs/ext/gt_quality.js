// @ts-check
/**
 * GT quality: is the ground truth itself right? Three cards: the labels of the sequences in the open results folder (POST metrics/gt_quality, no model and no sensor
 * data needed, calculated when the page opens), the checks over the original training files (command dataset_check of Run Control, its report stands here), and the
 * doubts no check answers yet. What leaving out bad splits would cost: data_quality_block.js. A case opens the player at its frame. Nothing is called good or bad: no limit has been agreed.
 * Words and counting: gt_quality_logic.js. Tests: tests/frontend/test_gt_quality.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { badge, errorBox, loading, segmented } from '../../components/ui.js';
import { SensorStateApi } from './sensor_state_api.js';
import { LauncherApi } from './launcher_api.js';
import { refusal } from './metrics_logic.js';
import { injectMetricsStyles } from './metrics_style.js';
import { openCommand } from './open_command.js';
import { showRecording } from './scene_facts_open.js';
import { reviewLine } from './label_review_line.js';
import { missingLabels } from './missing_labels_group.js';
import { timeText } from './turning_card.js';
import { lossBlock } from './data_quality_block.js';
import { REPORT as LOSS_REPORT, lossRuns, lossState } from './data_quality_logic.js';
import { CHECKS, GROUPS, OPEN, caseText, checkState, fired, headline, labelTimeText, nearFar, newestOf, pointsText, share, splits } from './gt_quality_logic.js';

const BUSY_MS = 2000, POLL_MS = 5000, RUNS = 200;
const REPORT = 'report/dataset_check.json';
const CONCERNS = 'docs/improvement_plans/CONCERNS.md';

/**
 * @param {HTMLElement} root @param {import('../registry.js').AppContext} ctx
 * @param {{state?: any, review?: any, launcher?: any, play?: (recording: string, frame: number | null, object?: string) => unknown, pollMs?: number}} [o] for tests
 * @returns {{unmount(): void}}
 */
export function mount(root, ctx, o = {}) {
  injectMetricsStyles();
  const base = ctx.client.base || '', api = o.state || new SensorStateApi(base), launcher = o.launcher || new LauncherApi(base);
  const play = o.play || ((/** @type {string} */ recording, /** @type {number | null} */ frame, object = '') => showRecording(ctx, recording, undefined, null, frame, object));
  const ts = /** @type {{kind?: string, open?: string, missing?: boolean, loss?: {kind?: string, fault?: string}}} */ (ctx.tabState('gt_quality')), ctl = new AbortController(), client = `gt_quality_${Math.random().toString(36).slice(2, 10)}`;
  /** @type {ReturnType<typeof setTimeout> | null} */ let timer = null;
  /** @type {ReturnType<typeof missingLabels> | null} its own question, asked once */ let missing = null;
  const labels = h('section', { class: 'ov-card', 'aria-label': 'Evaluated sequences' }), training = h('section', { class: 'ov-card', 'aria-label': 'Training data' });
  root.append(h('div', { class: 'tab' }, h('div', { class: 'tab-scroll' }, h('div', { class: 'dbg-page' },
    h('div', { class: 'ov-title' }, h('h2', null, 'GT quality')),
    h('p', { class: 'dbg-intro' }, 'Is the ground truth itself right? What is listed here is a suspicion, not a proven error: open a case and look.'),
    labels, training, doubts()))));

  const toDoc = (/** @type {string} */ doc) => { ctx.store.set({ doc }); ctx.navigate('docs'); };

  function doubts() {
    return h('section', { class: 'ov-card' }, h('h3', null, 'Doubts without a check'),
      h('p', { class: 'cg-dim' }, 'Nobody has measured these yet, so nothing here says they are fine.'),
      h('ul', { class: 'gq-open' }, OPEN.map(([id, text]) => h('li', null, h('b', null, id), ` ${text}`))),
      h('button', { type: 'button', class: 'lc-more', onclick: () => toDoc(CONCERNS) }, 'All doubts and their state'));
  }

  // ---- the labels of the evaluated sequences
  const head = (/** @type {any} */ ...more) => h('div', { class: 'dbg-head' }, h('div', { class: 'dbg-what' }, h('h3', null, 'Evaluated sequences'),
    h('p', null, 'The labels of the results folder that is open in the player. No model needed.')), ...more);

  async function ask() {
    for (;;) {
      try { return (await api.post('metrics/gt_quality', { client }, ctl.signal)).answer; } catch (err) {
        if (ctl.signal.aborted || isAbortError(err) || /** @type {any} */ (err).code !== 'busy') throw err;
        await new Promise((done) => setTimeout(done, BUSY_MS));                // the numbers of another page are calculated first
        if (ctl.signal.aborted) throw err;
      }
    }
  }

  async function loadLabels() {
    clear(labels).append(head(), loading('Checking the labels, a few seconds …'));
    try {
      const answer = await ask();
      if (!ctl.signal.aborted) drawLabels(answer);
    } catch (err) {
      if (ctl.signal.aborted || isAbortError(err)) return;
      const why = refusal(/** @type {any} */ (err), '').message;
      clear(labels).append(head(), h('p', { role: 'alert' }, why), h('div', { class: 'dbg-foot gq-foot' }, h('button', { type: 'button', class: 'btn', onclick: () => { void loadLabels(); } }, 'Try again'),
        h('button', { type: 'button', class: 'lc-more', title: 'The results folder is chosen there', onclick: () => ctx.navigate('player') }, 'Open the player')));
    }
  }

  /** @param {any} a */
  function drawLabels(a) {
    if (!a.kinds.length) { clear(labels).append(head(), h('p', null, 'This results folder has no labelled frames. Build the scene facts in Run Control, then come back.')); return; }
    const k = a.kinds.find((/** @type {any} */ x) => x.label_kind === ts.kind) || a.kinds[0], rules = new Map(k.rules.map((/** @type {any} */ r) => [r.rule, r]));
    const pick = a.kinds.length > 1 ? segmented(a.kinds.map((/** @type {any} */ x) => ({ value: String(x.label_kind), label: `${x.label_kind} labels` })), String(k.label_kind), (v) => { ts.kind = v; drawLabels(a); }, 'Kind of labels') : null;
    const num = (/** @type {number} */ v) => v.toLocaleString('en-US');

    /** @param {import('./gt_quality_logic.js').Rule} rule */
    const row = (rule) => {
      const r = /** @type {any} */ (rules.get(rule.id)), on = ts.open === rule.id, can = r.fired > 0;
      const line = h('tr', { class: can ? 'go' : '', title: rule.why, ...(can ? { tabindex: '0', role: 'button', 'aria-expanded': String(on), onclick: toggle, onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } } } : {}) },
        h('td', null, can ? `${on ? '▾' : '▸'} ${rule.name}` : rule.name), h('td', { class: 'r' }, fired(r)), h('td', { class: 'r' }, share(r.fired, r.checked)), h('td', { class: 'r' }, can ? `${num(r.recordings)} of ${num(r.recordings_checked)}` : ''));
      function toggle() { ts.open = on ? '' : rule.id; drawLabels(a); /** @type {HTMLElement | null} */ (labels.querySelector(`[data-rule="${rule.id}"]`))?.focus({ preventScroll: true }); }
      line.dataset.rule = rule.id;
      return on && can ? [line, h('tr', { class: 'gq-more' }, h('td', { colspan: '4' }, h('p', null, rule.why), reviewLine(ctx, { rule: rule.id, label_kind: k.label_kind }, ctl.signal), splits(r).map((t) => h('p', { class: 'cg-dim' }, t)),
        h('p', { class: 'cg-dim' }, r.cases.length < r.fired ? `The ${r.cases.length} largest, at most two per sequence. Click one: the player opens at this frame.` : 'Click one: the player opens at this frame.'),
        h('div', { class: 'gq-cases' }, r.cases.map((/** @type {any} */ c) => h('button', { type: 'button', class: 'btn btn-sm', title: c.recording_key, onclick: () => play(c.recording_key, c.frame_index, c.object_key) }, `▶ ${caseText(c, r.unit)}`)))))] : [line];
    };
    missing ||= missingLabels(ctx, { signal: ctl.signal, state: api, view: ts, ...(o.review ? { api: o.review } : {}), ...(o.pollMs ? { pollMs: o.pollMs } : {}) });
    missing.show(k.label_kind);
    const t = k.label_time, worst = t.by_recording.worst[0], points = pointsText(k.points_by_turn), lidar = k.moments.lidar;
    const time = h('div', { class: 'gq-time' }, h('h4', null, 'While we turn'),
      h('p', null, h('b', null, labelTimeText(t, a.settings)), t.time.ms === null || t.verdict === 'fixed' ? '' : ` · ${timeText(t.time)}${nearFar(t) ? ` · ${nearFar(t)}` : ''}`,
        worst && t.verdict !== 'fixed' ? h('button', { type: 'button', class: 'btn btn-sm gq-worst', onclick: () => play(worst.recording_key, null) }, `▶ Worst sequence: ${timeText({ ms: worst.ms })}`) : ''),
      h('p', { class: 'cg-dim' }, 'Parked vehicles seen from our own position. It compares the labels with our position, not with the lidar.'),
      points ? h('p', { class: 'cg-dim', title: 'Median number of lidar points in the boxes of parked vehicles within 50 m. Fewer points and more empty boxes while we turn: boxes and points drift apart' }, `Lidar in parked vehicles: ${points}`) : '',
      h('p', { class: 'cg-dim' }, lidar.median_ms === null ? 'These sequences have no lidar.' : `Lidar sample to frame time: ${lidar.median_ms} ms typical, ${lidar.max_ms} ms at most${lidar.without ? `, missing in ${num(lidar.without)} frames` : ''}.`),
      h('button', { type: 'button', class: 'lc-more', title: 'The card "Error while we turn" at the end of the Scorecard', onclick: () => ctx.navigate('scorecard') }, 'The same for the boxes of the models'));
    clear(labels).append(head(pick), h('p', { class: 'gq-head' }, headline(k, a.settings)), h('p', { class: 'cg-dim' }, `${num(k.recordings)} ${k.recordings === 1 ? 'sequence' : 'sequences'}, ${num(k.frames)} frames, ${num(k.labels)} labels${k.without_track ? `, ${num(k.without_track)} of them without a track` : ''}.`),
      h('div', { class: 'gq-wide' }, h('table', { class: 'mx-tbl gq-tbl' }, GROUPS.map((g) => [h('thead', null, h('tr', null, h('th', null, g.title), h('th', { class: 'r' }, 'found'), h('th', { class: 'r' }, 'share'), h('th', { class: 'r' }, 'sequences'))), h('tbody', null, g.rules.map(row))]), missing.parts)), time);
  }

  // ---- the checks over the original training files
  const reports = /** @type {Map<string, any>} */ (new Map());      // run name -> its report

  async function loadTraining() {
    try {
      const runs = (await launcher.call('GET', 'runs', undefined, { q: { limit: RUNS }, signal: ctl.signal })).runs || [], got = newestOf(runs), loss = lossRuns(runs);
      await Promise.all([...Object.values(got).map((x) => [x.report, REPORT]), [loss.shown, LOSS_REPORT]].map(async ([report, file]) => {
        if (report && !reports.has(report.name)) try { reports.set(report.name, JSON.parse(await launcher.file(report.name, file))); } catch { /* the run was deleted a moment ago: shown without a result */ }
      }));
      if (ctl.signal.aborted) return;
      drawTraining(got, loss);
      if (CHECKS.some((c) => checkState(got[c.id]).live) || lossState(loss, null).live) timer = setTimeout(() => { void loadTraining(); }, o.pollMs || POLL_MS);
    } catch (err) {
      if (!ctl.signal.aborted && !isAbortError(err)) clear(training).append(h('h3', null, 'Training data'), errorBox(err, () => { void loadTraining(); }));
    }
  }

  const toLog = (/** @type {string} */ run) => { ctx.tabState('launcher').run = run; ctx.navigate('launcher'); };

  /** @param {Record<string, any>} got @param {ReturnType<typeof lossRuns>} loss */
  function drawTraining(got, loss) {
    clear(training).append(h('h3', null, 'Training data'), h('p', { class: 'cg-dim' }, 'Checks over the original files. Try takes minutes and shows how long all take; the full run can take hours, can be stopped and goes on later. The test data is never read.'),
      ...CHECKS.map((c) => {
        const at = got[c.id], state = checkState(at), rep = at && at.report && reports.get(at.report.name);
        const go = (/** @type {string} */ mode, /** @type {string} */ text) => h('button', { type: 'button', class: 'btn', title: 'Opens the form with this check filled in. Nothing is started yet', onclick: () => openCommand(ctx, 'dataset_check', { DCHECK_NAME: c.id, DCHECK_MODE: mode }) }, text);
        return h('div', { class: 'gq-check', dataset: { check: c.id } }, h('div', { class: 'dbg-head' }, h('div', { class: 'dbg-what' }, h('h4', null, c.name, ' ', badge(state.text, state.live ? 'info' : '')), h('p', null, c.question)),
          at ? h('button', { type: 'button', class: 'lc-more', onclick: () => toLog(at.last.name) }, 'Log') : '', state.live ? '' : [go('try', 'Try'), go('run', 'Run')]),
          rep ? [h('p', { class: 'gq-verdict' }, rep.verdict), h('details', null, h('summary', null, `Numbers (${rep.recordings_done} recordings)`), h('pre', { class: 'lc-log gq-lines', tabindex: '0' }, rep.lines.join('\n')))] : '');
      }),
      lossBlock(ctx, ts.loss ||= {}, loss, loss.shown && reports.get(loss.shown.name), { toDoc, toLog }),
      h('details', { class: 'gq-who' }, h('summary', null, 'Who is late in a turn? How to read the results together'), h('table', { class: 'mx-tbl' }, h('thead', null, h('tr', null, ['points against labels', 'labels against our position', 'so it is'].map((x) => h('th', null, x)))),
        h('tbody', null, [['off', 'fine', 'the lidar time'], ['off', 'off by the same, other sign', 'the labels'], ['fine', 'off', 'the labels were probably drawn on the lidar points and share its error, or our position is late'], ['fine', 'fine', 'the model, if its boxes are off while we turn']].map((r) => h('tr', null, r.map((x) => h('td', null, x))))))));
  }

  if (ctx.client.mode !== 'api') clear(labels).append(head(), h('p', null, 'The checks run on the workbench server. This page runs without it.'));
  else {
    clear(training).append(h('h3', null, 'Training data'), loading('Looking for earlier checks …'));
    void loadLabels();
    void loadTraining();
  }
  return { unmount() { ctl.abort(); if (timer) clearTimeout(timer); void api.post('metrics/cancel', { client }).catch(() => {}); } };
}
