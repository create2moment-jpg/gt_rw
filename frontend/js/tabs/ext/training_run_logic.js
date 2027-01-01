// @ts-check
/**
 * Run Control, "Training run id": the checkpoint of a run is taken from a training run, so that the wrong file is not evaluated by mistake and the
 * results name their training. Pure: what the box under the field says and offers, and why Start is off. The drawing and the requests are
 * training_run.js; the downloads are the ones of the Model Forensic page. Tests: tests/frontend/test_training_run.js.
 */
import { ckptList, confirmNeeded, failureHint, fileGroups, jobView, lanView, parseCkptName, pickCheckpoint, runIdProblem, singleFileBlocked, statusView } from './mf_bridge_logic.js';
import { shortRun } from './result_layers_logic.js';

/**
 * What is known about the training run of the form.
 * @typedef {Object} TrainingState
 * @property {string} run the id this state is about
 * @property {any} status the bridge's status answer, null = not asked yet
 * @property {any} found the run's resolve answer, null = not here (or not asked yet)
 * @property {boolean} asked the run was looked for
 * @property {any} job the download or list job, null = none
 * @property {any[]} remote its files in the cloud, from "Another checkpoint"
 * @property {string} error of the last request
 */

/** @param {string} run @param {any} [status] @returns {TrainingState} */
export const emptyState = (run, status = null) => ({ run, status, found: null, asked: false, job: null, remote: [], error: '' });

/** The checkpoints of the run that are on this machine, ``last.ckpt`` first. @param {TrainingState} s */
export const localCheckpoints = (s) => (s.found ? ckptList(s.found) : []);

/** The checkpoint to put into the form: the one that is in it when it belongs to the run, else ``last.ckpt``, else the highest step; '' = none. @param {TrainingState} s @param {string} file */
export function chosenFile(s, file) {
  const hit = pickCheckpoint(localCheckpoints(s), file);
  return hit ? hit.path : '';
}

/** Checkpoints of the run that are not on this machine yet. @param {TrainingState} s */
export const remoteCheckpoints = (s) => fileGroups(s.remote).flatMap((g) => g.checkpoints).filter((f) => !f.cached);

/** Is a download or a list of this run going? @param {TrainingState} s */
export const working = (s) => jobView(s.job).active;

/** Why the bridge cannot be used, '' = it can. Its own page has the button for each of these. @param {any} st */
export function bridgeProblem(st) {
  if (!st) return '';
  const view = statusView(st);
  if (!view.usable) return `${view.headline} Set it up, or empty this field and choose a file.`;
  if (lanView(st)) return 'Downloads are switched off, because the workbench can be reached from other machines.';
  if (confirmNeeded(st)) return 'Model Forensic is not confirmed yet: press "Confirm and allow" on its page.';
  return '';
}

/**
 * @typedef {Object} TrainingView
 * @property {string} text one sentence @property {'' | 'warn'} kind
 * @property {('download' | 'cancel' | 'others' | 'setup')[]} actions the buttons, in order
 * @property {string} blocked why Start is off, '' = it is not
 */

/** @param {TrainingState | null} s @param {string} run @param {string} file the checkpoint in the form @returns {TrainingView} */
export function trainingView(s, run, file) {
  /** @type {(text: string, blocked: string, actions?: TrainingView['actions'], kind?: '' | 'warn') => TrainingView} */
  const say = (text, blocked, actions = [], kind = '') => ({ text, kind, actions, blocked });
  if (!run) return say('', '');
  const wrong = runIdProblem(run);
  if (wrong) return say(wrong, wrong, [], 'warn');
  if (!s || s.run !== run || (!s.asked && !s.error && !s.status)) return say('Looking for this training run ...', 'still looking for this training run');
  const local = localCheckpoints(s), listing = s.job && s.job.steps && s.job.steps[0] === 'list', others = singleFileBlocked(s.status) ? [] : /** @type {const} */ (['others']);
  const mine = local.some((c) => c.path === file);
  const blocked = mine ? '' : local.length ? 'the chosen file is not a checkpoint of this training run: choose one of its checkpoints, or empty Training run id' : 'download its checkpoint first, or empty this field and choose a file';
  if (working(s)) return say(listing ? 'Reading the list of its files ...' : jobView(s.job).text, blocked, ['cancel']);
  const bridge = bridgeProblem(s.status);
  const hint = failureHint(s.job);
  const failed = s.job && s.job.finished && s.job.state !== 'done' && s.job.state !== 'cancelled'
    ? `${hint.text || s.job.error || 'The download failed.'}${hint.kind ? ' Correct it on the Model Forensic page.' : ''}` : '';
  if (failed || s.error) return say(failed || s.error, blocked, bridge ? ['setup'] : [...(local.length ? [] : /** @type {const} */ (['download'])), 'setup'], 'warn');
  if (local.length) return say(mine ? '' : 'The chosen file is not a checkpoint of this training run.', blocked, bridge ? [] : [...others], mine ? '' : 'warn');
  if (bridge) return say(bridge, blocked, ['setup'], 'warn');
  if (!s.asked) return say('Looking for this training run ...', blocked);
  return say(s.found ? 'This training run has no checkpoint on this machine.' : 'Its checkpoint is not on this machine yet.', blocked, ['download', ...others]);
}

/** The config of the training, from its composed config; '' = not known. @param {TrainingState} s */
export const trainedWith = (s) => String((s.found && s.found.config_name) || '');

/**
 * What the box says about the config: nothing when the form has the one of the training. @param {TrainingState} s @param {string} config the one in the form
 * @param {boolean} known is the config of the training in the list @returns {{text: string, kind: '' | 'warn', button: '' | 'use' | 'get'} | null}
 */
export function configView(s, config, known) {
  if (!s.found || !localCheckpoints(s).length || working(s)) return null;
  const own = trainedWith(s);
  if (!own) return bridgeProblem(s.status) ? null : { text: 'The config of this training is not on this machine. ', kind: '', button: 'get' };
  if (own === config) return { text: `Trained with the config above.`, kind: '', button: '' };
  return known ? { text: `Trained with ${own}. The config above is another one. `, kind: 'warn', button: 'use' }
    : { text: `Trained with ${own}, which the chosen project folder does not have: switch the project to its branch, or choose a config that fits.`, kind: 'warn', button: '' };
}

/** What the closed Checkpoint line says: "3f9a12c0 · last.ckpt". @param {string} run @param {string} file */
export function trainingText(run, file) {
  return `${shortRun(run)} · ${file ? parseCkptName(file).name : 'no checkpoint yet'}`;
}
