// @ts-check
/**
 * Result layers, the column beside the player: the models of the recording (look, role, shown, solo, score limit), their scores on this sequence and
 * the card of the selected object. Elements only; the state and what follows from it belong to result_layers.js.
 */
import { h } from '../../core/util.js';
import { GT_COLORS, gtColor, palette } from '../../core/colors.js';
import { segmented } from '../../components/ui.js';
import { patchRegion } from './sensor_state_patch.js';
import { BOX, LABEL, bitsOf, clusterFacts, classesOf, labelFreeSummary, limitFor, modelBeside, notJudgedWords, pairFacts, popcount, rangeWords, sequenceCounts } from './result_layers_logic.js';
import { DASHES, NEUTRAL, SLOT_COLORS, drawCloseup, gtInk } from './result_layers_draw.js';
import { createOtherRuns } from './other_runs.js';
import { trackSection } from './result_layers_tracks.js';
import { MAX_ABOUT, lineSwatch, shortDate } from './result_layers_model.js';

const ROLES = [['', 'no role'], ['online', 'online'], ['offline', 'offline'], ['reference', 'reference']];
const LINES = [['solid', 'solid line'], ['dashed', 'dashed'], ['dotted', 'dotted'], ['dashdot', 'dash and dot']];
const META = [['model_family', 'model'], ['config_name', 'config'], ['checkpoint_sha256', 'checkpoint'], ['training_run', 'training run'], ['checkpoint_name', 'checkpoint file'], ['tags', 'tags'], ['remark', 'remark'], ['training_step', 'training step'], ['training_data', 'trained on'], ['sensors', 'sensors'],
  ['change_note', 'note'], ['created_utc', 'added'], ['source_kind', 'source'], ['lowest_score', 'lowest stored score'], ['max_boxes', 'most boxes per frame']];
/** What a model has at a chosen box without a label (`clusterFacts`); 'box' = the same without labels. @type {Record<string, string>} */
export const CLUSTER_WORDS = { hit: 'found the label', false: 'false box', box: 'has a box', low: 'score too low', out: 'not counted', none: 'no box', range: 'out of its range', gap: 'not evaluated' };
const CLUSTER_PIPS = /** @type {Record<string, string>} */ ({ hit: 'full', false: 'full', low: 'half', out: 'none', none: 'empty', range: 'none', gap: 'none' });
const GT_ROW = 'gt';
const fam = (/** @type {any} */ i) => i.family || i.id;
const GONE = 'not evaluated here', NBSP = '\u00a0';        // never empty: the row keeps its elements when the text comes and goes
const RAD = 180 / Math.PI;
const num = (/** @type {number | null} */ v) => (v === null ? '–' : v.toFixed(2));
const plural = (/** @type {number} */ n, /** @type {string} */ one, /** @type {string} */ many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/**
 * @typedef {Object} PanelEnv
 * @property {any[]} infos the results that are listed @property {any[]} all every result of the recording @property {number} absent chosen ones that are not here @property {import('./result_layers_logic.js').LayerSet | null} set @property {import('./result_layers_logic.js').Evaluation | null} ev
 * @property {number} mask @property {number} frame @property {number} solo index or -1 @property {string} state @property {string} message
 * @property {import('./result_layers_draw.js').Selection | null} sel @property {any} rec @property {(l: number) => {center: number[], size: number[], yaw: number}} labelBox
 */

export class LayersPanel {
  /**
   * @param {{st: any, color: (i: number) => string, line: (i: number) => string, base: string, env: () => PanelEnv, show: (k: string, on: boolean) => void, solo: (k: string) => void,
   *   gtShown: () => boolean, showGt: (on: boolean) => void, gtLook: (name: string) => void, limit: (k: string, v: number) => void, look: (models: Record<string, any>) => void, scope: (v: 'common' | 'own') => void, recording: () => string, compare: (recording: string, ids: string[]) => void, reload: () => void, together: () => string[], addRuns: (o: {ticked: string[], start: string, screen: {run_id: string, name: string}[]}) => void, jump: (label: number) => void}} o
   */
  constructor(o) {
    this.o = o;
    this.head = h('div', { class: 'rl-head' });
    this.list = h('div', { class: 'rl-list' });
    this.note = h('div', { class: 'rl-note', role: 'status', hidden: true });
    // every run has a results folder of its own and the list shows the open one: the way to the others stands right below it
    this.more = h('button', { class: 'btn btn-sm rl-more', type: 'button', title: 'This list shows the run that is open. Tick more of your runs to see them together on this recording', onclick: () => this.o.addRuns(this.others.onScreen()) }, '+ Add other runs …');
    this.others = createOtherRuns({ base: o.base, together: () => this.o.together(), add: (x) => this.o.addRuns(x) });
    this.table = h('div', { class: 'rl-table-host' });
    this.closeup = /** @type {HTMLCanvasElement} */ (h('canvas', { class: 'rl-closeup', role: 'img', 'aria-label': 'The boxes of the models and the label from above' }));
    this.card = h('div', { class: 'rl-card', hidden: true });
    this.root = h('div', { class: 'rl-panel', hidden: true }, h('section', null, this.head, this.list, this.note, this.others.el, this.more), this.card, h('section', null, this.table));
    /** what the card and the table show now @type {any[]} */ this.cardNow = [];
    /** @type {any[]} */ this.tableNow = [];
    /** run family whose details are open */
    this.editing = '';
    /** @type {(() => void) | null} */
    this.close = null;
    this.gone = false;
    /** @type {(() => void) | null} */
    this.unwatch = null;
  }

  destroy() {
    this.gone = true;
    this.others.destroy();
    if (this.close) this.close();
    if (this.unwatch) this.unwatch();
  }

  /** The end of an import is reported once, also when its dialog was closed or the page opened while it runs. */
  async watch() {
    if (this.unwatch) return;
    this.unwatch = () => {};
    const { watchImport } = await import('./result_layers_import.js');
    if (!this.gone) this.unwatch = watchImport({ base: this.o.base, onDone: () => this.o.reload() });
  }

  render() {
    this.renderHead();
    this.renderList();
    this.renderCard();
    this.renderTable();
  }

  renderHead() {
    patchRegion(this.head, [h('b', null, 'Models'), h('span', { class: 'spacer' }),
      h('button', { class: 'btn btn-sm', type: 'button', title: 'Choose a recording and the models to compare on it, with what is known about each', onclick: () => this.choose() }, 'Choose …'),
      h('button', { class: 'btn btn-sm', type: 'button', title: 'Add the saved results of a model run (a folder of the prediction saver)', onclick: () => this.addResults() }, 'Add results')], 'head');
  }

  async addResults() {
    const { openImportDialog } = await import('./result_layers_import.js');
    this.close = openImportDialog({ base: this.o.base, onDone: () => this.o.reload() });
  }

  /** The list of every recording with the models that were computed for it (result_layers_picker.js). */
  async choose() {
    const { openPicker } = await import('./result_layers_picker.js');
    const e = this.o.env(), th = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
    this.close = openPicker({ base: this.o.base, current: this.o.recording(), selected: e.infos.filter((i) => this.o.st.shown[fam(i)]).map((i) => i.id), colorOf: (s) => SLOT_COLORS[th][s],
      onCompare: (key, ids) => this.o.compare(key, ids), onLook: () => this.o.reload(), onMore: () => this.o.addRuns(this.others.onScreen()), onClose: () => { this.close = null; } });
  }

  renderList() {
    const { st, color } = this.o, e = this.o.env();
    const rows = e.infos.map((i) => {
      const k = fam(i), ly = e.set ? e.set.layers.find((l) => l.id === i.id) : undefined;
      const c = ly ? color(ly.index) : 'var(--text-faint)', on = !!st.shown[k] && !!ly;
      const now = ly && e.ev ? e.ev.limits[ly.index] : 0, perClass = typeof now !== 'number', limit = limitFor(now, ''), title = i.title || i.name, gone = !!ly && e.frame >= 0 && !ly.evaluated[e.frame];
      const val = h('output', { class: 'rl-limit-value' }, perClass ? 'per class' : limit.toFixed(2));
      const range = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: String(i.score_floor), max: '0.95', step: '0.01', value: String(limit), disabled: !ly, 'aria-label': `Score limit of ${title}`,
        style: `--rl:${c}`, title: `Boxes under this score do not count. The run stored boxes from ${i.score_floor} on. Double-click: back to the ${typeof i.release_score === 'object' ? 'limits per class' : 'limit'} the run was matched with.`,
        oninput: () => { val.textContent = Number(range.value).toFixed(2); this.o.limit(k, Number(range.value)); },
        ondblclick: () => { delete st.limits[k]; this.o.show(k, !!st.shown[k]); } }));
      return h('div', { class: `rl-row${gone ? ' gone' : ''}${on ? '' : ' off'}${st.solo === k ? ' solo' : ''}`, dataset: { id: i.id } },
        h('div', { class: 'rl-row-top' },
          h('label', { class: 'rl-name', title: this.metaText(i) }, h('input', { type: 'checkbox', checked: on, disabled: !ly, 'aria-label': `Show ${title}`, onchange: (/** @type {Event} */ x) => this.o.show(k, /** @type {HTMLInputElement} */ (x.target).checked) }),
            lineSwatch(c, i.draw || i.line), h('span', null, title)),
          i.role ? h('span', { class: `rl-role ${i.role}` }, i.role) : null,
          h('span', { class: 'spacer' }),
          h('button', { class: `btn btn-sm rl-solo${st.solo === k ? ' active' : ''}`, type: 'button', disabled: !ly, 'aria-pressed': String(st.solo === k), title: 'Only this model, with all its boxes', onclick: () => this.o.solo(k) }, 'Solo'),
          h('button', { class: 'btn btn-icon', type: 'button', title: 'Name, colour, line and role; what is known about the model', 'aria-label': `Details of ${title}`, 'aria-expanded': String(this.editing === k), onclick: () => { this.editing = this.editing === k ? '' : k; this.renderList(); } }, '⋯')),
        modelBeside(i) ? h('div', { class: 'rl-row-config', title: 'The config and the checkpoint this model was evaluated with' }, modelBeside(i)) : null,
        rangeWords(i) || classesOf(i).length ? h('div', { class: 'rl-row-config', title: `Judged within: ${rangeWords(i) || 'not recorded'}\nClasses: ${classesOf(i).join(', ') || 'not recorded'}` },
          [rangeWords(i), classesOf(i).length ? plural(classesOf(i).length, 'class', 'classes') : ''].filter(Boolean).join(' · ')) : null,
        ly ? h('div', { class: 'rl-row-limit' }, h('span', null, 'score from'), range, val, h('span', { class: 'rl-here' }, gone ? GONE : NBSP), i.synthetic ? h('span', { class: 'rl-synthetic', title: 'Made from the labels with known noise, not by a model' }, 'synthetic') : null)
          : h('div', { class: 'rl-row-limit' }, e.set ? `not matched within ${st.distance} m` : ''),
        ly && i.release_score && typeof i.release_score === 'object' ? h('div', { class: 'rl-row-limit', title: 'The run was matched with a limit per class. Moving the slider sets one limit for all of them.' }, `${perClass ? '' : 'one limit for all; matched with '}${Object.entries(i.release_score).map(([c, v]) => `${c} ${v}`).join(', ')}, others ${i.release_base}`) : null,
        this.editing === k ? this.editor(i) : null);
    });
    if (e.set && !e.set.labelFree) rows.unshift(this.gtRow());
    patchRegion(this.list, rows, `${gtInk(this.theme())}|${this.o.gtShown()}|${e.infos.map((i) => i.id)}|${!!e.set}|${e.set ? e.set.layers.map((l) => l.id) : ''}|${this.editing}|${e.infos.map((i) => [i.title, i.slot, i.line, i.role])}`);
    const more = e.all.length - e.infos.length, notes = [more > 0 ? `${plural(more, 'more model')} of this recording ${more === 1 ? 'is' : 'are'} not listed: at most 8 are shown at once. Use Choose to pick others.` : '',
      e.absent > 0 ? `${plural(e.absent, 'chosen model')} ${e.absent === 1 ? 'is' : 'are'} not available on this recording.` : ''];
    const main = e.state === 'loading' ? 'Loading the boxes …' : e.message || (e.state === 'empty' ? 'No model was computed for this recording yet. Add the saved results of a run, or choose another recording.' : '');
    const text = [main, ...notes].filter(Boolean).join(' ');
    this.note.hidden = !text;
    this.note.textContent = text;
    if (st.on && e.state !== 'loading') this.others.update(this.o.recording(), e.all, e.infos.filter((i) => st.shown[fam(i)]));
    this.renderFrame();
  }

  /** What changes with every frame: whether a model evaluated it, and the card. */
  renderFrame() {
    const e = this.o.env();
    for (const ly of e.set ? e.set.layers : []) {
      const row = /** @type {HTMLElement | null} */ (this.list.querySelector(`[data-id="${CSS.escape(ly.id)}"]`)), here = row && row.querySelector('.rl-here');
      if (!row || !here) continue;
      const gone = e.frame >= 0 && !ly.evaluated[e.frame];
      row.classList.toggle('gone', gone);
      const say = gone ? GONE : NBSP;
      if (here.textContent !== say) here.textContent = say;
    }
    this.renderCard();
  }

  /** @param {any} i */
  metaText(i) {
    const m = i.meta || {};
    return [i.title || i.name, i.about || '', `range: ${rangeWords(i) || 'not recorded'}`, `classes: ${classesOf(i).join(', ') || 'not recorded'}`, ...META.filter(([k]) => m[k] !== null && m[k] !== undefined).map(([k, t]) => `${t}: ${k === 'created_utc' ? shortDate(m[k]) : m[k]}`)].filter(Boolean).join('\n');
  }

  theme() { return /** @type {'dark' | 'light'} */ (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'); }

  /** The dots to choose a colour; one that another row has says so and cannot be taken. @param {{color: string, label: string, on: boolean, taken: string, pick: () => void}[]} dots */
  dots(dots) {
    return h('div', { class: 'rl-slots', role: 'radiogroup', 'aria-label': 'Colour' }, dots.map((d) => h('button', { type: 'button', role: 'radio', 'aria-checked': String(d.on), 'aria-label': d.label, class: d.on ? 'on' : '',
      style: `background:${d.color}`, disabled: !!d.taken && !d.on, title: d.taken && !d.on ? `${d.label}: used by ${d.taken}` : d.label, onclick: d.pick })));
  }

  /** The labels, as the first row: shown or not, and their colour. */
  gtRow() {
    const th = this.theme(), on = this.o.gtShown(), open = this.editing === GT_ROW, used = (/** @type {number} */ s) => this.o.env().infos.filter((i) => i.slot === s).map((i) => i.title || i.name).join(', ');
    return h('div', { class: `rl-row${on ? '' : ' off'}`, dataset: { id: GT_ROW } },
      h('div', { class: 'rl-row-top' },
        h('label', { class: 'rl-name', title: 'The labelled boxes' }, h('input', { type: 'checkbox', checked: on, 'aria-label': 'Show GT', onchange: (/** @type {Event} */ x) => this.o.showGt(/** @type {HTMLInputElement} */ (x.target).checked) }),
          lineSwatch(gtInk(th), 'solid'), h('span', null, 'GT (labels)')),
        h('span', { class: 'spacer' }),
        h('button', { class: 'btn btn-icon', type: 'button', title: 'Colour of the labels', 'aria-label': 'Colour of the labels', 'aria-expanded': String(open), onclick: () => { this.editing = open ? '' : GT_ROW; this.renderList(); } }, '⋯')),
      open ? h('div', { class: 'rl-edit' }, this.dots(GT_COLORS.map((name, n) => ({ color: n ? SLOT_COLORS[th][n - 1] : NEUTRAL[th], label: n ? `Colour ${n}` : 'Automatic', on: n ? gtColor(th) === SLOT_COLORS[th][n - 1] : !gtColor(th),
        taken: n ? used(n - 1) : '', pick: () => this.o.gtLook(name) })))) : null);
  }

  /** Name, colour, line and role of one model, and what is recorded about it. @param {any} i */
  editor(i) {
    const save = (/** @type {any} */ x) => this.o.look({ [i.model_key]: x });
    const th = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
    const name = /** @type {HTMLInputElement} */ (h('input', { class: 'input', type: 'text', value: i.name, maxlength: '120', 'aria-label': 'Name', onchange: () => { if (name.value.trim()) save({ name: name.value.trim() }); } }));
    const about = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'input', rows: '2', value: i.about || '', maxlength: String(MAX_ABOUT), placeholder: 'What is special about this model', 'aria-label': 'About this model', onchange: () => save({ about: about.value }) }));
    const pick = (/** @type {string} */ k, /** @type {string[][]} */ options, /** @type {string} */ label) => {
      const s = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': label, onchange: () => save({ [k]: s.value }) }, options.map(([v, t]) => h('option', { value: v }, t))));
      s.value = i[k];
      return s;
    };
    const m = i.meta || {};
    return h('div', { class: 'rl-edit' }, name, about,
      this.dots(SLOT_COLORS[th].map((c, n) => ({ color: c, label: `Colour ${n + 1}`, on: n === i.slot, pick: () => save({ slot: n }),
        taken: gtColor(th) === c ? 'GT' : this.o.env().infos.filter((x) => x.model_key !== i.model_key && x.slot === n).map((x) => x.title || x.name).join(', ') }))),
      h('div', { class: 'rl-edit-row' }, pick('line', LINES, 'Line'), pick('role', ROLES, 'Role')),
      h('dl', { class: 'ss-kv' }, [['range', rangeWords(i)], ['classes', classesOf(i).join(', ')]].flatMap(([t, v]) => [h('dt', null, t), h('dd', v ? null : { class: 'ss-unknown' }, v || 'not recorded')]), META.flatMap(([k, t]) => [h('dt', null, t), h('dd', m[k] === null || m[k] === undefined ? { class: 'ss-unknown' } : null, m[k] === null || m[k] === undefined ? 'not recorded' : k === 'created_utc' ? shortDate(m[k]) : String(m[k]))])));
  }

  // ------------------------------------------------------------------ scores of the sequence
  renderTable() {
    const { st, color, line } = this.o, e = this.o.env(), theme = document.documentElement.dataset.theme;
    const now = [e.set, e.ev, e.mask, st.scope, theme, e.infos.map((i) => [i.title, i.slot, i.draw, i.role]).join()];
    if (now.every((v, i) => v === this.tableNow[i])) return;                 // counting goes through every box of the recording
    this.tableNow = now;
    if (!e.set || !e.ev || !e.mask) { this.table.replaceChildren(); delete this.table.dataset.sig; return; }
    const set = e.set, layers = set.layers;
    const who = (/** @type {number} */ i) => h('th', { scope: 'row' }, lineSwatch(color(i), line(i)), h('span', { title: layers[i].name }, layers[i].name));
    const grid = (/** @type {[string, string][]} */ cols, /** @type {Node[]} */ rows) => h('table', { class: 'rl-table' }, h('thead', null, h('tr', null, h('th', null, ''), cols.map(([t, title]) => h('th', { title }, t)))), h('tbody', null, rows));
    if (set.labelFree) {
      const s = labelFreeSummary(set, e.ev, e.mask);
      patchRegion(this.table, [h('div', { class: 'rl-head' }, h('b', null, 'This sequence')), grid([['boxes', 'Boxes from the score limit on'], ['agree', 'Every model has a box there'], ['partly', 'Some of the models have a box there'], ['alone', 'Only this model has a box there']],
        s.perLayer.map((r) => h('tr', null, who(r.layer), [r.boxes, r.agree, r.partial, r.single].map((v) => h('td', null, String(v)))))),
      h('p', { class: 'rl-ground' }, 'This recording has no labels: the models can agree or differ, but nobody knows which one is right.')], `free|${s.perLayer.length}`);
      return;
    }
    const several = popcount(e.mask) > 1, scope = several ? st.scope : 'own';
    const got = sequenceCounts(set, e.ev.limits, e.mask, scope, e.ev);
    /** @type {string[]} */
    const lines = [];
    const g = got.ground;
    if (g) {
      const gone = g.left.byLayer.filter((b) => b.notEvaluated || b.unsupported || b.falseBoxes).map((b) => `${layers[b.layer].name} ${[b.notEvaluated ? `did not evaluate ${plural(b.notEvaluated, 'frame')}` : '', b.unsupported ? `does not cover ${plural(b.unsupported, 'label')}` : '', b.falseBoxes ? `has ${plural(b.falseBoxes, 'false box', 'false boxes')} where another model cannot have any` : ''].filter(Boolean).join(' and ')}`);
      lines.push(`Judged alike: ${g.left.framesTotal - g.left.frames} of ${plural(g.left.framesTotal, 'frame')}, ${g.left.labelsTotal - g.left.labels} of ${plural(g.left.labelsTotal, 'label')}.${gone.length ? ` Left out: ${gone.join('; ')}.` : ''}`);
      if (g.raised.length) lines.push(`Counted from score ${num(g.floor)} for ${g.raised.map((i) => layers[i].name).join(', ')}: another model stored nothing lower. The views use the limit above.`);
    } else if (several) lines.push('Each model on the frames and labels it covers: the numbers have different bases.');
    const out = got.rows.filter((r) => r.outside);
    if (out.length) lines.push(`Out of range, neither found nor missed: ${out.map((r) => `${layers[r.layer].name} ${plural(r.outside, 'label')}`).join(', ')}.`);
    const off = got.rows.filter((r) => layers[r.layer].info.role === 'offline');
    if (off.length && off.length < got.rows.length) lines.push('* Offline model: it sees more than an online one, so this is not like for like.');
    patchRegion(this.table, [
      h('div', { class: 'rl-head' }, h('b', null, 'This sequence'), h('span', { class: 'spacer' }), several ? segmented([{ value: 'common', label: 'Common', title: 'Only the frames, the range and the classes every shown model covers' }, { value: 'own', label: 'Own', title: 'Every model on what it covers itself' }], scope, (v) => this.o.scope(/** @type {any} */ (v)), 'Which frames and labels count') : null),
      grid([['P', 'Precision: how many of its boxes are right'], ['R', 'Recall: how many labels it found'], ['F1', 'Precision and recall in one number'], ['missed', 'Labels without a box: not detected, or the score is too low'], ['class', 'Labels with a box of the wrong class on them: detected, but named wrong. For P and R they count as not found and as a false box'], ['false', 'Boxes with no object there. Boxes of the wrong class on an object are counted under class'], ...(several ? /** @type {[string, string][]} */ ([['only', 'Labels only this model found']]) : [])],
        got.rows.map((r) => { const row = h('tr', null, who(r.layer), [num(r.precision), num(r.recall), num(r.f1), String(r.fn - r.wrongClass), String(r.wrongClass), String(r.falseBoxes - r.wrongClass), ...(several ? [String(r.onlyHit)] : [])].map((v) => h('td', null, v)));
          if (layers[r.layer].info.role === 'offline' && lines.some((l) => l.startsWith('*'))) /** @type {HTMLElement} */ (row.firstChild).append(' *');
          return row; })),
      ...lines.map((l) => h('p', { class: 'rl-ground' }, l))], `${several}|${got.rows.length}|${lines.length}`);
  }

  // ------------------------------------------------------------------ the selected object
  renderCard() {
    const { color, line } = this.o, e = this.o.env(), theme = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
    const now = [e.set, e.ev, e.sel && e.sel.kind, e.sel && e.sel.ref, e.frame, e.mask, e.solo, theme, e.infos.map((i) => [i.title, i.slot, i.draw]).join(), this.root.clientWidth];
    if (now.every((v, i) => v === this.cardNow[i])) return;
    this.cardNow = now;
    this.card.hidden = !(e.set && e.ev && e.sel);
    if (!e.set || !e.ev || !e.sel) { this.card.replaceChildren(); return; }
    const { set, ev, sel, frame } = e, isLabel = sel.kind === 'label', free = set.labelFree;
    const facts = pairFacts(set, ev, frame, isLabel ? { label: sel.ref } : { cluster: sel.ref });
    const shown = bitsOf(e.solo >= 0 ? 1 << e.solo : e.mask), member = (/** @type {number} */ i) => facts.members.find((m) => m.layer === i);
    const box = isLabel ? null : clusterFacts(set, ev, frame, sel.ref, shown);
    const near = isLabel ? e.labelBox(sel.ref).center : box && box.at ? box.at : [0, 0], cls = box ? box.cls : set.labels.cls[sel.ref];
    const judged = shown.filter((i) => ev.layers[i].label[sel.ref] <= LABEL.MISS_NONE);
    const count = box ? box.falses : judged.filter((i) => ev.layers[i].label[sel.ref] === LABEL.HIT).length;
    const LABEL_LOOK = [['full', 'found'], ['half', 'score too low'], ['empty', 'not detected'], ['none', 'not evaluated'], ['none', 'out of its range'], ['none', 'not counted']];
    const rows = shown.map((i, n) => {
      const m = member(i), c = box && box.rows[n];
      const o = isLabel ? ev.layers[i].other[sel.ref] : -1;
      const [pip, word] = o >= 0 ? ['other', `wrong class: ${set.layers[i].box.cls[o]}`] : c ? [CLUSTER_PIPS[c.state], CLUSTER_WORDS[free && c.state === 'false' ? 'box' : c.state]] : ev.layers[i].label[sel.ref] === LABEL.UNSUPPORTED ? ['none', notJudgedWords(set.layers[i], sel.ref, cls)] : LABEL_LOOK[ev.layers[i].label[sel.ref]];
      const far = m && m.dLabel !== null ? `${m.dLabel.toFixed(2)} m` : '', turn = m && m.dyawLabel !== null ? `${Math.abs(m.dyawLabel * RAD).toFixed(0)}°` : '';
      return h('tr', null, h('th', { scope: 'row' }, h('i', { class: `rl-pip ${pip}`, style: `--rl:${color(i)}`, 'aria-hidden': 'true' }), h('span', { title: set.layers[i].name }, set.layers[i].name), h('small', null, word)),
        h('td', null, m ? m.score.toFixed(2) : '–'), isLabel ? h('td', null, far || '–') : null, isLabel ? h('td', null, turn || '–') : null);
    });
    const pairs = facts.pairs.filter((p) => shown.includes(p.a) && shown.includes(p.b));
    const left = shown.length - judged.length;
    const lead = !box ? !judged.length ? 'no shown model could judge it' : `${count === judged.length ? 'found by every shown model' : count ? `found by ${count} of ${judged.length}` : 'found by none'}${left ? `, ${left} could not judge it` : ''}`
      : free ? `${count} of ${shown.length} models have a box here` : count > 1 ? `${count} models put a box here, without a label` : count ? 'a box without a label' : 'no box counts as false here with these score limits';
    const g = set.labels;
    let nearest = Infinity;
    if (!isLabel && !set.labelFree) for (let k = g.start[frame]; k < g.start[frame + 1]; k++) { const l = g.order[k]; if (!g.ignore[l] && g.cls[l] === cls) nearest = Math.min(nearest, Math.hypot(e.labelBox(l).center[0] - near[0], e.labelBox(l).center[1] - near[1])); }
    const named = isLabel ? undefined : facts.members.find((m) => shown.includes(m.layer) && ev.layers[m.layer].otherOf[m.box] >= 0);
    const wrong = named ? `. It stands on a ${g.cls[ev.layers[named.layer].otherOf[named.box]]}: detected, wrong class` : '';
    const next = !wrong && nearest < 20 ? nearest <= set.distance ? `. A label of this class is ${nearest.toFixed(1)} m away, but it already has another box: one box counts per label` : `. The nearest label of this class is ${nearest.toFixed(1)} m away, over the ${set.distance} m a box may be off` : !wrong && box && box.falses && !free ? '. No label of this class is near' : '';
    const tracks = isLabel ? trackSection({ set, ev, label: sel.ref, layers: shown, color, jump: (l) => this.o.jump(l) }) : null;
    this.card.replaceChildren(
      h('div', { class: 'rl-card-title' }, h('b', null, box && !free && box.falses ? `False box, ${cls}` : cls), h('span', null, `${Math.hypot(near[0], near[1]).toFixed(0)} m away`)),
      h('div', { class: 'rl-card-lead' }, lead, box && box.hits && !free ? `. ${plural(box.hits, 'model')} found the label next to it` : box && box.shared ? '. Worth a look at the label' : '', wrong, next),
      this.closeup,
      h('table', { class: 'rl-table rl-facts' }, h('thead', null, h('tr', null, h('th', null, ''), h('th', null, 'score'), isLabel ? h('th', { title: 'Distance of the centre to the label, on the ground' }, 'off by') : null, isLabel ? h('th', { title: 'Heading against the label' }, 'turned') : null)), h('tbody', null, rows)),
      ...(tracks ? [tracks] : []),
      ...(pairs.length ? [h('div', { class: 'rl-between' }, h('span', null, 'Between the models'), pairs.map((p) => h('div', null, lineSwatch(color(p.a), line(p.a)), lineSwatch(color(p.b), line(p.b)),
        h('b', null, `${p.dist.toFixed(2)} m`), h('b', null, `${Math.abs(p.dyaw * RAD).toFixed(0)}°`))))] : []));
    const pal = palette(), near2 = /** @type {any[]} */ ([]);
    for (let k = g.start[frame]; k < g.start[frame + 1]; k++) { const l = g.order[k]; if (!g.ignore[l]) near2.push({ box: e.labelBox(l), mine: isLabel && l === sel.ref }); }
    const pose = (/** @type {{layer: number, box: number}} */ m) => { const b = set.layers[m.layer].box, i = m.box; return { center: [b.x[i], b.y[i], b.z[i]], size: [b.l[i], b.w[i], b.h[i]], yaw: b.yaw[i] }; };
    drawCloseup(this.closeup, { width: Math.max(200, this.card.clientWidth - 24), height: 132, theme, bg: pal.bg, dim: pal.textDim,
      labels: near2, models: facts.members.filter((m) => shown.includes(m.layer)).map((m) => ({ box: pose(m), color: color(m.layer), dash: DASHES[line(m.layer)], low: m.status === BOX.BELOW })) });
  }
}
