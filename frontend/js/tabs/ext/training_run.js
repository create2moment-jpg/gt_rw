// @ts-check
/**
 * Run Control, the box under "Training run id" (what it says: training_run_logic.js): the checkpoints of that training run that are on this machine,
 * "Download checkpoint" with its progress, and "Another checkpoint". It uses the routes of the Model Forensic page as they are, with their
 * confirmation; what is missing there is one sentence and a button to that page.
 */
import { h, clear } from '../../core/util.js';
import { MfBridgeApi } from './mf_bridge_api.js';
import { ckptLabel, ckptToExport, fileLabel, runIdProblem, sameRun, wantedCkpt } from './mf_bridge_logic.js';
import { chosenFile, configView, emptyState, trainedWith, localCheckpoints, remoteCheckpoints, trainingText, trainingView, working } from './training_run_logic.js';

const POLL_MS = 1500;
const TYPING_MS = 500;
const READY_MS = 15000;   // the longest look into the downloads is 5 s (mf_bridge/runs.py)
const LABELS = { download: 'Download checkpoint', cancel: 'Cancel', others: 'Another checkpoint ...', setup: 'Open Model Forensic' };

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{run: () => string, file: () => string, fill: (path: string) => void, changed: () => void, config?: () => string, hasConfig?: (name: string) => boolean, fillConfig?: (name: string) => void}} form the values of the form; ``fill`` puts a
 *   checkpoint into it; ``changed``: what the box says, or whether Start is allowed, is another one now
 * @param {MfBridgeApi} [api]
 */
export function createTrainingRun(ctx, form, api = new MfBridgeApi(ctx.client.base || '')) {
  const el = h('div', { class: 'lc-training', role: 'status' });
  let s = emptyState('');
  /** @type {{name: string, stage: string} | null} */ let want = null;   // the one file that is being downloaded
  /** @type {ReturnType<typeof setTimeout> | undefined} */ let timer;
  let gone = false, drawn = '', asked = '';   // asked: the run somebody just chose, its config goes into the form too; a form that is only opened again keeps its own
  /** @type {{of: typeof s, done: Promise<void>} | null} */ let looking = null;

  /** Run a request about the present run; an answer that comes after the id was changed is dropped. @param {() => Promise<void>} work */
  const about = async (work) => {
    const mine = s;
    mine.error = '';
    try { await work(); } catch (err) { mine.error = /** @type {any} */ (err).message || String(err); }
    if (!gone && mine === s) draw();
  };

  /** @param {typeof s} mine @param {any} [answer] the run's files, when a job just told them */
  const take = (mine, answer) => {
    if (gone || mine !== s) return;
    mine.found = answer || null;
    mine.asked = true;
    const best = want && answer ? ckptToExport(answer, want) : chosenFile(mine, form.file());
    want = null;
    if (best && best !== form.file()) form.fill(best);
    const config = trainedWith(mine);
    if (asked === mine.run && config && form.fillConfig && form.hasConfig?.(config)) { asked = ''; if (config !== form.config?.()) form.fillConfig(config); }
  };

  const look = () => {
    clearTimeout(timer);
    const mine = { of: s, done: about(lookUp).then(() => { if (looking === mine) looking = null; }) };
    looking = mine;
    return mine.done;
  };
  const lookUp = async () => {
    const mine = s;
    mine.status = await api.status().catch((err) => { if (err.status === 404) return { enabled: false }; throw err; });
    if (!mine.status.available) { mine.asked = true; return; }
    const answer = await api.resolve(mine.run).catch((err) => { if (err.status === 404) return null; throw err; });   // 404: not downloaded yet
    take(mine, answer);
    const going = ((await api.jobs()).jobs || []).find((/** @type {any} */ j) => !j.finished && sameRun(j.run, mine.run) && j.steps && j.steps[0] !== 'list');
    if (going && !gone && mine === s) follow(async () => going, async () => take(mine, await api.resolve(mine.run)));   // started before this page was opened
  };

  /** @param {() => Promise<any>} begin @param {(job: any) => Promise<void>} end after the job is done */
  const follow = (begin, end) => about(async () => {
    const mine = s;
    mine.job = await begin();
    const tick = async () => {
      if (gone || mine !== s) return;
      try { mine.job = await api.job(mine.job.id); } catch (err) { mine.job = null; throw err; }   // the page does not know how it goes on: say why
      if (mine.job.finished) { if (mine.job.state === 'done') await end(mine.job); } else timer = setTimeout(() => about(tick), POLL_MS);
    };
    if (!gone && mine === s) { draw(); await tick(); }
  });

  /** @type {Record<string, () => void>} */ const acts = {
    config: () => { const mine = s; asked = mine.run; follow(() => api.start(mine.run, 'configs'), async () => take(mine, await api.resolve(mine.run))); },
    download: () => { const mine = s; asked = mine.run; follow(() => api.start(mine.run, form.fillConfig ? 'both' : 'checkpoint_only'), async () => take(mine, await api.resolve(mine.run))); },
    cancel: () => { about(async () => { if (s.job) s.job = await api.cancel(s.job.id); }); },
    others: () => { const mine = s; follow(() => api.list(mine.run), async () => { mine.remote = (await api.files(mine.run)).files || []; if (!remoteCheckpoints(mine).length) mine.error = 'This training run has no other checkpoint.'; }); },
    setup: () => ctx.navigate('mf_bridge'),
  };
  /** @param {string} ref */
  const fetchOne = (ref) => {
    const mine = s;
    want = wantedCkpt(mine.remote, [ref]);
    follow(() => api.downloadFiles(mine.run, [ref]), async () => { mine.remote = []; take(mine, await api.resolve(mine.run)); });
  };

  function draw() {
    const run = form.run(), file = form.file(), view = trainingView(s, run, file), local = localCheckpoints(s), far = working(s) ? [] : remoteCheckpoints(s);
    const trained = form.config ? configView(s, form.config(), form.hasConfig?.(trainedWith(s)) ?? false) : null;
    const sig = JSON.stringify([view, run, file, local, far, trained]);
    if (sig === drawn) return;
    drawn = sig;
    clear(el);
    el.hidden = !run;
    if (s.run === run && local.length) {
      const pick = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Checkpoint of this training run', disabled: working(s), onchange: () => form.fill(pick.value) },
        local.some((c) => c.path === file) ? null : h('option', { value: '' }, 'choose a checkpoint'), local.map((c) => h('option', { value: c.path }, ckptLabel(c)))));
      pick.value = local.some((c) => c.path === file) ? file : '';
      el.append(pick);
    }
    if (view.text) el.append(h('div', { class: view.kind === 'warn' ? 'lc-warn' : 'lc-training-text' }, view.text));
    if (far.length) {
      const pick = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Checkpoints that are not on this machine' }, far.map((f) => h('option', { value: f.ref }, fileLabel(f)))));
      el.append(h('div', { class: 'lc-path-row' }, pick, h('button', { type: 'button', class: 'btn btn-sm', onclick: () => fetchOne(pick.value) }, 'Download')));
    }
    const buttons = view.actions.filter((a) => !(a === 'others' && far.length));
    if (buttons.length) el.append(h('div', { class: 'lc-row' }, ...buttons.map((a) => h('button', { type: 'button', class: `btn btn-sm ${a === 'download' ? 'btn-primary' : ''}`, onclick: acts[a] }, LABELS[a]))));
    if (trained && s.run === run) {
      el.append(h('div', { class: `lc-training-config ${trained.kind === 'warn' ? 'lc-warn' : 'lc-training-text'}` }, trained.text, trained.button
        ? h('button', { type: 'button', class: 'btn btn-sm', onclick: () => { if (trained.button === 'use') form.fillConfig?.(trainedWith(s)); else acts.config(); } }, trained.button === 'use' ? 'Use it' : 'Get its config') : null));
    }
    form.changed();
  }

  /** The values of the form changed. */
  const sync = () => {
    const run = form.run();
    if (run !== s.run) {
      s = emptyState(run);
      want = null;
      clearTimeout(timer);
      if (run && !runIdProblem(run)) timer = setTimeout(look, TYPING_MS);
    }
    draw();
  };

  /**
   * For a start without a look at the form ("Continue", "Run the night"): waits until it is known whether the checkpoint in the form is one of the
   * training run. '' = it is; else why nothing may be started. A checkpoint that the box put in its place is a "no": that is another model.
   * @param {number} [ms] the longest wait
   */
  const ready = async (ms = READY_MS) => {
    const run = form.run(), file = form.file();
    if (!run) return '';
    sync();
    if (!s.asked && !runIdProblem(run)) {   // also after a look that failed: it is tried once more
      /** @type {ReturnType<typeof setTimeout> | undefined} */ let limit;
      await Promise.race([looking && looking.of === s ? looking.done : look(), new Promise((done) => { limit = setTimeout(done, ms); })]);
      clearTimeout(limit);
    }
    if (gone || form.run() !== run) return 'the form was changed meanwhile, check it, then press Start';
    if (!s.asked && !s.error && !runIdProblem(run)) return `it could not be looked up within ${Math.round(ms / 1000)} s, press Start when the form shows its checkpoint`;
    if (form.file() !== file) return `the checkpoint of that run (${file || 'none'}) is not one of this training run on this machine; the form has another one now, check it, then press Start`;
    const why = trainingView(s, run, file).blocked;
    return why && s.error ? `${s.error} (${why})` : why;
  };

  return {
    el,
    sync,
    /** The training run was chosen by hand: its config is wanted too. */
    typed: () => { asked = form.run(); },
    ready,
    /** Why Start is off, '' = it is not. */
    blocked: () => trainingView(s, form.run(), form.file()).blocked,
    text: () => trainingText(form.run(), form.file()),
    unmount() { gone = true; clearTimeout(timer); },
  };
}
