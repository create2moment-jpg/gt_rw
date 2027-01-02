// @ts-check
/**
 * Judging label suspicions in the Sensor Player: one case after the other, one key each. GT quality starts it with `tabState('player').labelReview` (what is judged);
 * without that this module adds nothing. An answer is taken only when its case is drawn, and the next case comes only when the answer is saved.
 * Words: label_review_logic.js. Opening a case: player_case.js. Counting and storing: backend/gtdebug_backend/label_review.
 */
import { h, clear, copyText, downloadBlob, isAbortError } from '../../core/util.js';
import { isTypingTarget } from '../../core/keyboard.js';
import { LabelReviewApi } from './label_review_api.js';
import { answerName, answersOf, caseNumber, earlierText, endText, goOnText, likelyNext, limitsOf, objectText, reasonText, saidText, usageText, wordsOf } from './label_review_logic.js';
import { pathOf, pathOfBoxes } from './label_path.js';
import { createPathView } from './label_path_view.js';
import { injectLabelReviewStyles } from './label_review_style.js';

const NOTE_MAX = 500;

/** @typedef {import('./label_review_api.js').Want} Want */
/** 'list': the cases are read; 'open': a case is on its way; 'ask': a case waits for its answer; 'save'; 'end'; 'stop': the list cannot be read
 * @typedef {'list' | 'open' | 'ask' | 'save' | 'end' | 'stop'} Phase */

/**
 * @param {{ctx: import('../registry.js').AppContext, ts: any, openCase: (c: any, signal: AbortSignal) => Promise<import('./player_case.js').Opened>, ahead?: (c: any) => Promise<any>, early?: (at: any) => void, stored?: () => {rows: any[], ego: any[]} | null,
 *   closeCase?: () => void, showEveryBox: () => void, settings: () => void, api?: LabelReviewApi}} env `ts`: tab state of the player; `closeCase`: no case is on screen any more; `ahead`: read the facts of a case before it is asked for and say where its frame is;
 *   `early`: load that frame, never after the player was left; `stored`: the stored labels of the sequence on screen, for the path of the object
 * @returns {{bar: HTMLElement, destroy(): void} | null} null: nothing is judged
 */
export function createLabelReview({ ctx, ts, openCase, ahead, early, stored: storedLabels, closeCase, showEveryBox, settings, api = new LabelReviewApi(ctx.client.base || '') }) {
  /** @type {Want | null} */ const want = ts.labelReview || null;
  if (!want) return null;
  injectLabelReviewStyles();
  const { source } = want;
  const life = new AbortController();
  let opening = new AbortController();
  /** @type {Phase} */ let phase = 'list';
  /** @type {any} answer of the queue route */ let list = null;
  /** @type {any} */ let now = null;                                        // the case on screen or on its way
  /** @type {import('./player_case.js').Opened | null} */ let opened = null;  // how the opening of `now` ended
  /** @type {{id: string, before: any}[]} */ const done = [];               // answered since the page was opened, each with the answer it replaced, for undo
  let drawn = false;                                                        // the path of the case is known, or why there is none
  let turn = 0;                                                             // a late answer of an earlier step is not ours
  let skipped = '', said = '', problem = '', note = '';
  let searching = false;                                                    // the search for these cases has no answer now: only GT quality starts it
  /** @type {(() => void) | null} */ let again = null;

  // ---- the bar: its elements stay, so the focus of the keyboard stays too
  const line = h('p', { class: 'lr-case' }), more = h('p', { class: 'lr-more' }), last = h('p', { class: 'lr-said', role: 'status' }), why = h('p', { class: 'lr-why', role: 'alert' });
  const file = h('code'), stored = h('p', { class: 'lr-file', hidden: true }, 'Your answers are stored in ', file, h('button', { type: 'button', class: 'btn', onclick: () => { void copyPath(); } }, 'Copy path'));
  const key = (/** @type {string} */ k, /** @type {string} */ name, /** @type {() => void} */ fn, cls = '', title = '') => h('button', { type: 'button', class: `btn ${cls}`, ...(title ? { title } : {}), 'aria-keyshortcuts': k, onclick: (/** @type {Event} */ e) => { if (/** @type {HTMLElement} */ (e.currentTarget).getAttribute('aria-disabled') !== 'true') fn(); } }, h('kbd', null, k), h('span', null, name));
  const answers = answersOf(source).map((a) => ({ ...a, el: key(a.key, a.name, () => { void judge(a.verdict); }, 'lr-answer', a.title) }));
  const skip = key('s', 'Skip', () => { void judge('skipped'); }), undo = key('z', 'Undo', () => { void takeBack(); }), noteBtn = key('e', 'Note', () => openNote(true)), leave = key('x', 'Leave', () => close());
  const field = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'text', maxlength: String(NOTE_MAX), placeholder: 'For the label team, saved with your answer', 'aria-label': 'Note' }));
  const noteRow = h('div', { class: 'lr-note', hidden: true }, h('span', null, 'Note'), field, h('button', { type: 'button', class: 'btn', onclick: () => openNote(false) }, h('kbd', null, 'Enter'), 'Keep'));
  const keys = h('div', { class: 'lr-keys' }, answers.map((a) => a.el), h('span', { class: 'lr-gap' }), skip, undo, noteBtn, leave), other = h('div', { class: 'lr-keys', hidden: true });
  const path = createPathView();
  const bar = h('section', { class: 'lr-bar', 'aria-label': 'Judge labels' }, h('div', { class: 'lr-text' }, line, more, last, why), noteRow, keys, path.el, other, stored);

  /** The case was drawn and its sequence is on screen: looking at the frames beside it is part of judging. What cannot be looked at can only be skipped or "Unsure". @param {string} verdict */
  const may = (verdict) => phase === 'ask' && elsewhere() !== 'sequence' && (opened?.state === 'drawn' || verdict === 'unsure' || verdict === 'skipped');
  /** The user went to another sequence or frame: 'sequence' | 'frame' | ''. */
  function elsewhere() {
    const at = opened && opened.at, s = ctx.store.getState();
    return !at || phase !== 'ask' ? '' : s.run !== at.run || s.seq !== at.seq ? 'sequence' : s.frame !== at.index ? 'frame' : '';
  }

  function render() {
    const s = list && list.summary, at = phase === 'ask' || phase === 'open' || phase === 'save', away = elsewhere();
    /** @type {Node[]} */ let offer = [];
    const button = (/** @type {string} */ text, /** @type {() => void} */ fn, first = false) => h('button', { type: 'button', class: `btn${first ? ' btn-primary' : ''}`, onclick: fn }, text);
    if (phase === 'list') { line.textContent = 'Reading the cases …'; more.textContent = ''; }
    else if (phase === 'stop') { line.textContent = searching ? 'The cases are not there yet' : 'The cases cannot be read'; more.textContent = ''; offer = searching ? [button('Back to GT quality', close, true)] : [button('Try again', () => { void load(); }, true), button('Back to GT quality', close)]; }
    else if (phase === 'end') {
      const t = endText(s, skipped, source), go = goOnText(s);
      line.textContent = `${t.title}. ${t.text}`;
      more.textContent = [s.range ? usageText(list.usage) : '', ...limitsOf(list, source)].filter(Boolean).join(' ');
      if (s.next_case_id) offer.push(button(s.block_end ? go : 'Answer the skipped cases', () => { void show(s.next_case_id); }, true));
      offer.push(button('Back to GT quality', close, !offer.length));
      if (s.found_wrong) offer.push(button('Download for the label team', () => { void download(); }));
      if (done.length) offer.push(key('z', 'Undo', () => { void takeBack(); }));
    } else {
      line.textContent = `${caseNumber(now, s)} · ${reasonText(now, list)}`;
      more.textContent = phase === 'open' ? 'Opening …' : phase === 'save' ? 'Saving …' : [earlierText(list.answers[now.case_id]), objectText(now, want?.rule || '')].filter(Boolean).join(' · ');
      if (phase === 'ask' && again) offer.push(button('Try again', again, true));
      if (phase === 'ask' && opened?.state === 'no_recording') offer.push(button('Open it again', () => { void show(now.case_id); }), button('Player settings', settings));
      if (phase === 'ask' && opened?.hidden) offer.push(button('Show every box', () => { showEveryBox(); void show(now.case_id); }, true));
      if (away) offer.push(button(`Back to the ${away === 'frame' ? 'frame of the ' : ''}case`, () => { void show(now.case_id); }, away === 'sequence'));
    }
    last.textContent = said;
    why.textContent = problem || (phase === 'ask' && opened && opened.state !== 'drawn' ? `${opened.why}${opened.at ? '' : ' The picture is still the one before.'} Skip it, or answer Unsure.` : away === 'sequence' ? 'Another sequence is on screen.' : '');
    why.hidden = !why.textContent;
    more.hidden = !more.textContent;
    const off = (/** @type {HTMLElement} */ el, /** @type {boolean} */ v) => el.setAttribute('aria-disabled', String(v));
    for (const a of answers) off(a.el, !may(a.verdict));
    off(skip, !may('skipped'));
    off(undo, !done.length || phase === 'save');
    off(noteBtn, phase !== 'ask');
    /** @type {HTMLElement} */ (noteBtn.lastChild).textContent = note ? 'Note, written' : 'Note';
    keys.hidden = !at;
    path.el.hidden = !at || (phase === 'ask' && !drawn);                     // on the way to the next case its place stays, so that the views keep their size
    if (!at) noteRow.hidden = true;
    clear(other).append(...offer);
    other.hidden = !offer.length;
    stored.hidden = phase !== 'end' || !list.file || !Object.keys(list.answers).length;
    file.textContent = list?.file || '';
  }

  // ---- steps
  async function load() {
    const my = ++turn;
    phase = 'list'; searching = false; problem = ''; again = null; render();
    try {
      const got = await api.ask('queue', { ...want }, life.signal);
      if (my !== turn) return;
      const id = got.summary.next_case_id;
      if (id && !got.cases.some((/** @type {any} */ c) => c.case_id === id)) throw new Error('The next case is not in the list.');
      list = got;
      if (got.damaged_lines.length) said = `${got.damaged_lines.length} unreadable lines in the file of the answers were left out`;
      if (id) await show(id); else finish('');
    } catch (err) {
      if (my !== turn || isAbortError(err)) return;
      phase = 'stop';
      searching = /** @type {any} */ (err).code === 'not_calculated';
      problem = searching && /** @type {any} */ (err).details?.state === 'calculating' ? 'The search for missing labels is still running. GT quality shows when it is done.' : /** @type {any} */ (err).status === 404 && !/** @type {any} */ (err).code ? 'Judging labels is switched off (Settings, Plug-ins).' : message(err);
      render();
    }
  }

  /** @param {string} id */
  async function show(id) {
    const c = list.cases.find((/** @type {any} */ x) => x.case_id === id);
    if (!c) return readAgain();
    const my = ++turn;
    opening.abort();
    opening = new AbortController();
    now = c;
    note = list.answers[id]?.note || '';
    openNote(false, false);
    phase = 'open'; opened = null; path.show(null); problem = ''; again = null; skipped = ''; render();
    try {
      const got = await openCase(now, opening.signal);
      if (my !== turn) return;
      opened = got;
    } catch (err) {
      if (my !== turn || isAbortError(err)) return;
      opened = { state: 'no_recording', why: message(err), at: null };
    }
    phase = 'ask';
    const labels = opened.at && storedLabels?.();
    drawn = !!labels;
    render();
    path.show(!labels ? null : c.boxes ? pathOfBoxes(labels, c) : pathOf(labels, c, want?.rule || '', list.unit));
    const next = ahead && likelyNext(list.cases, list.answers, id);
    if (next) ahead?.(next).then((at) => { if (at && !life.signal.aborted) early?.(at); }).catch(() => {});       // only a head start: the case is asked for again when its turn comes
  }

  /** The list on this page is not the one of the backend any more. */
  function readAgain() {
    said = wordsOf(source).changed;
    done.length = 0;
    return load();
  }

  /** @param {string} verdict */
  async function judge(verdict) {
    if (!may(verdict)) return;
    const c = now, before = list.answers[c.case_id] || null;
    openNote(false);
    if (!await save(c, verdict, note, () => { void judge(verdict); })) return;
    done.push({ id: c.case_id, before });
    said = saidText(c, verdict, source);
    const s = list.summary;
    if (!s.next_case_id || s.block_end || s.next_case_id === c.case_id) finish(s.next_case_id === c.case_id ? c.case_id : ''); else await show(s.next_case_id);
  }

  async function takeBack() {
    const step = done[done.length - 1];
    if (!step || phase === 'save' || phase === 'list') return;
    const { id } = step, c = list.cases.find((/** @type {any} */ x) => x.case_id === id);
    const before = ['changed', 'other_models'].includes(step.before?.state) ? null : step.before;          // an answer to the label as it was, or about other models, must not count for this case
    opening.abort();
    const text = list.answers[id]?.note || '';
    if (!await save(c, before?.verdict || 'withdrawn', before?.note || '', () => { void takeBack(); })) return;
    done.pop();
    said = before ? `Case ${c.position}: back to ${answerName(before.verdict, source)}` : `Case ${c.position}: answer taken back`;
    const shown = show(id);
    note = text;
    render();
    await shown;
  }

  /** @param {any} c @param {string} verdict @param {string} text @param {() => void} retry @returns {Promise<boolean>} saved, and still the step on screen */
  async function save(c, verdict, text, retry) {
    const my = ++turn, before = phase, was = now;
    now = c; phase = 'save'; problem = ''; again = null; render();
    try {
      const got = await api.ask('judge', { ...want, case_id: c.case_id, verdict, note: text }, life.signal);
      if (my !== turn) return false;
      if (got.answer) list.answers[c.case_id] = got.answer; else delete list.answers[c.case_id];
      list.summary = got.summary;
      return true;
    } catch (err) {
      if (my !== turn || isAbortError(err)) return false;
      now = was;
      if (/** @type {any} */ (err).code === 'list_changed') { void readAgain(); return false; }
      if (before === 'open') { void show(now.case_id); said = `Not taken back: ${message(err)}`; render(); return false; }       // its opening was stopped for the undo
      phase = before; problem = /** @type {any} */ (err).code === 'label_review_file' ? message(err) : `Not saved: ${message(err)}`; again = retry;
      render();
      return false;
    }
  }

  /** @param {string} justSkipped */
  function finish(justSkipped) {
    phase = 'end'; skipped = justSkipped; now = null; opened = null; closeCase?.();
    render();
    /** @type {HTMLElement | null} */ (other.querySelector('.btn-primary'))?.focus({ preventScroll: true });
  }

  async function download() {
    try { downloadBlob(`wrong_labels_${list.usage}.csv`, await api.csv(list.usage, life.signal)); problem = ''; } catch (err) { if (isAbortError(err)) return; problem = `No file: ${message(err)}`; }
    render();
  }

  async function copyPath() {
    said = await copyText(list.file) ? 'Path copied' : 'The browser does not allow copying here: select the path instead';
    render();
  }

  /** @param {boolean} on @param {boolean} [keep] take over what was typed */
  function openNote(on, keep = true) {
    if (on && phase !== 'ask') return;
    const had = !noteRow.hidden;
    if (had && !on && keep) note = field.value.trim();
    if (on) field.value = note;
    noteRow.hidden = !on;
    if (on) field.focus(); else if (had) field.blur();
    render();
  }

  function close() { ts.labelReview = null; ctx.navigate('gt_quality'); }

  /** @param {KeyboardEvent} e */
  function onKey(e) {
    if (e.defaultPrevented || e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || isTypingTarget(e.target)) return;
    const a = answers.find((x) => x.key === e.key);
    if (a) void judge(a.verdict);
    else if (e.key === 's') void judge('skipped');
    else if (e.key === 'z') void takeBack();
    else if (e.key === 'e') openNote(true);
    else if (e.key === 'x') close();
    else return;
    e.preventDefault();
  }
  field.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== 'Escape') return;
    e.preventDefault(); e.stopPropagation();
    openNote(false, e.key === 'Enter');
  });
  // a held Enter or Space must not answer case after case, and Space on a button of the bar does not play
  bar.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && e.target instanceof HTMLButtonElement) { if (e.repeat) e.preventDefault(); e.stopPropagation(); } });
  window.addEventListener('keydown', onKey);
  const unsub = ctx.store.subscribe(() => { if (phase === 'ask') render(); }, (s) => [s.run, s.seq, s.frame]);

  void load();
  return {
    bar,
    destroy() {
      turn++;
      life.abort();
      opening.abort();
      unsub();
      path.destroy();
      window.removeEventListener('keydown', onKey);
      bar.remove();
    },
  };
}

/** @param {unknown} err */
const message = (err) => String(/** @type {any} */ (err).message || err);
