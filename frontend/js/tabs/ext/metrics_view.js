// @ts-check
/**
 * Metrics for any selection: the data source "sensor state" of Query & Cohorts (backend ext/sensor_state.py, routes metrics/...). Left the queries of
 * commands/queries and the facts; right the SQL (a condition gives metrics, a complete SELECT its table), runs, distance and score limit, and the
 * answer. Asking is this file, texts and numbers are metrics_logic.js, drawing is metrics_result.js, the lists are metrics_list.js.
 *
 * One answer is on screen at a time: every request has a number, and an answer that is not the newest one is dropped. A new distance shows its main
 * numbers at once, from the table of all distances that came with the last answer.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { segmented, toast } from '../../components/ui.js';
import { SensorStateApi } from './sensor_state_api.js';
import { insertAt } from './cohorts_logic.js';
import { factMeaning, fullName, plainValue } from './sensor_state_facts.js';
import { setupForm } from './sensor_state_setup.js';
import { applyToLauncher as openFactsForm } from './scene_facts_logic.js';
import { injectSensorStateStyles } from './sensor_state_style.js';
import { DISTANCES, andText, atDistance, count, fileName, findQueries, forKind, importCommand, isSelect, refusal, runLabel } from './metrics_logic.js';
import { resultCards, selectCard } from './metrics_result.js';
import { LETTERS, MAX_MODELS, chooseRun, chosenRuns, closePair, makeFirst, openPair, removeRun, replaceRuns, setRunAt, usableRuns } from './metrics_many_logic.js';
import { ResultList } from './metrics_list.js';
import { fineOf, whyBody } from './metrics_why_logic.js';
import { injectMetricsStyles } from './metrics_style.js';
import { followMatch, runningMatch } from './metrics_match.js';
import { createReportButton } from './metrics_report.js';
import { createWeakPanel } from './metrics_weak.js';
import { CatalogueApi } from './result_layers_picker.js';
import { labelSets } from './identity.js';
import { chip, helpButton, loadSets, oldStoreNote, setSelect } from './sets_ui.js';
import { setOrRunChanged, usableSet } from './sets_logic.js';

const HIDE = new Set(['frame_key', 'object_key', 'track_key', 'key_source', 'label_set', 'track_label_set', 'meta_json', 'frame_clock', 'start_ns', 'frame_time_ns', 'track_first_ns', 'track_last_ns',
  'hidden_by_object_key', 'track_track_id', 'track_class', 'kind']);
const FACT_GROUPS = [['both', 'Objects and boxes', ''], ['scene', 'Scene and recording', ''], ['label', 'Labels only', 'a false box does not have them: recall only']];

/** @param {HTMLElement} host @param {import('../registry.js').AppContext} ctx */
export function createMetricsView(host, ctx) {
  injectMetricsStyles();
  injectSensorStateStyles();
  document.documentElement.toggleAttribute('data-metrics-view', true);
  const tab = ctx.tabState('cohorts');
  /** What the user chose; it survives a change of tab. */
  const st = (tab.metrics = Object.assign({ text: '', name: '', a: '', b: '', more: [], back: null, score: null, distance: 2, any: false, by: 'class', kind: '', mode: 'weak', side: 'queries', list: '', why: '', run: 'a', page: 0, sort: ['', 1], seen: '', set: '' }, tab.metrics));
  const api = new SensorStateApi(ctx.client.base || '');
  const life = new AbortController();
  const me = `tab_${Math.random().toString(36).slice(2, 12)}`;

  /** @type {any} */ let status = null;
  /** @type {import('./sets_logic.js').Listing | null} the sensor sets and the set of every run */ let sets = null;
  /** @type {any} runs and match sets */ let have = null;
  /** @type {any[]} */ let queries = [];
  /** @type {string[]} */ let kinds = [];
  /** @type {any} columns of the facts with unit and meaning */ let docs = new Map();
  /** @type {{name: string, type: string, of: string}[] | null} */ let facts = null;
  /** @type {{out: any, base: string} | null} the newest answer */ let last = null;
  /** @type {{message: string, steps: import('./metrics_logic.js').Step[]} | null} */ let refused = null;
  /** @type {any} state of a matching */ let job = null;
  /** @type {ReturnType<typeof createWeakPanel> | null} */ let weak = null;
  /** @type {ReturnType<typeof createReportButton> | null} */ let report = null;
  const modes = h('div', { class: 'mx-row' }), queryBox = h('div', { class: 'mx-main' });
  let seq = 0, busy = false, asking = '', find = '', saving = false, factsFailed = '';
  /** @type {AbortController | null} */ let ctl = null;

  const side = h('aside', { class: 'mx-side' }), main = h('div', { class: 'mx-main' });
  const purpose = h('p', { class: 'mx-purpose' }), values = h('div', { class: 'mx-keys' }), bar = h('div', { class: 'mx-row' }), knobs = h('div', { class: 'mx-row mx-knobs' });
  const saveHost = h('div', null), progress = h('div', { class: 'mx-prog' }), jobHost = h('div', null), pairHost = h('div', null), result = h('div', { class: 'mx-out', 'aria-live': 'polite' });
  const sql = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'mx-sql', spellcheck: 'false', 'aria-label': 'Condition or SELECT', placeholder: "class = 'PassengerCar' AND distance_m < 40        (empty: everything)" }));
  const list = new ResultList({ st, fine: fineUsable, askFine: askFineList, label: whyLabel, ask: ({ swap, ...doc }, signal) => { const b = body(); return api.post('metrics/run', { ...b, by: null, label_kind: kind(), runs: swap ? b.runs.reverse() : b.runs, client: `${me}_list`, ...doc }, signal); }, open, changed: () => { drawResult(); reveal(); } });

  main.addEventListener('change', () => { if (report) report.draw(); });        // another run or sensor set, in either view: the page shown is not about it
  sql.addEventListener('input', () => { st.text = sql.value; st.name = ''; drawPurpose(); drawQueries(); drawBar(); drawKnobs(); });
  sql.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); run(); }
    e.stopPropagation();                                   // no shortcuts of the workbench while writing
  });

  // ------------------------------------------------------------------ start
  async function start() {
    clear(host).append(h('div', { class: 'mx' }, h('div', { class: 'mx-main', style: 'grid-column:1/-1' }, h('p', { class: 'mx-purpose' }, 'Looking at the store …'))));
    try {
      status = await api.status(life.signal);
      if (!status.enabled || !status.store || status.store.state !== 'ok') { needSetup(); return; }
      const [o, q, v, c, m] = await Promise.all([api.get('metrics', undefined, life.signal), api.get('metrics/queries', undefined, life.signal),
        api.get('values', { column: 'label_kind' }, life.signal).catch(() => ({ values: [] })), api.columns('', life.signal), api.get('metrics/match', undefined, life.signal)]);
      have = o;
      if (st.set) sets = await loadSets(api, life.signal);            // a set chosen earlier is checked before the first question; else the list never holds anything up
      else loadSets(api, life.signal).then((l) => { sets = l; if (l && l.sets.length && have && have.match_sets && have.match_sets.length) { drawKnobs(); if (weak && st.mode === 'weak') weak.load(); } }).catch(() => {});
      st.set = usableSet(sets, st.set);
      queries = q.queries;
      for (const p of q.problems) toast(p, 'warn');
      kinds = (v.values || []).map((/** @type {any} */ x) => x.value).filter((/** @type {any} */ x) => typeof x === 'string' && x);
      docs = new Map(c.columns.map((/** @type {any} */ x) => [x.name, x]));
      if (m.state === 'running') follow(m);
    } catch (err) {
      if (isAbortError(err)) return;
      problem(refusal(/** @type {any} */ (err), ''));
      return;
    }
    if (!have.module || !have.match_sets.length) { needData(); return; }
    const ids = have.match_sets.map((/** @type {any} */ m) => m.match_set_id);
    usableRuns(st, ids);
    if (kinds.length > 1 ? !kinds.includes(st.kind) : st.kind) st.kind = kinds.length > 1 ? kinds[0] : '';
    sql.value = st.text;
    clear(queryBox).append(h('section', { class: 'mx-card' }, purpose, sql, values, h('div', { style: 'height:8px' }), bar, saveHost, knobs), progress, pairHost, result);
    if (weak) weak.unmount();
    weak = createWeakPanel({ api, st, setField: () => setField(() => { if (weak) weak.load(); }), sets: () => have.match_sets, life: life.signal, me: `${me}_weak`, kindField, openPlayer: open, restart: start, match,
      openQuery: ({ text, list: what, run: of }) => { st.mode = 'query'; if (st.more.length) openPair(st, st.b); st.list = what; st.why = ''; st.run = of; toList = true; drawMode(); setText(text); } });
    if (report) report.unmount();
    report = createReportButton({ api, st, sets: () => have.match_sets, me: `${me}_report` });
    clear(main).append(modes, jobHost, queryBox, weak.el);
    clear(host).append(h('div', { class: 'mx' }, side, main));
    drawSide();
    drawPurpose();
    drawBar();
    drawKnobs();
    drawMode();
    if (st.mode === 'query') run(); else weak.load();
    nameModels();
  }

  /** The names of the models, as Storage and the Overview say them. Never holds anything up; without the catalogue the run names stay. */
  async function nameModels() {
    if (ctx.client.mode !== 'api') return;
    const catalogue = await new CatalogueApi(ctx.client.base || '', (u, o) => fetch(u, { ...o, signal: life.signal })).catalogue().catch(() => null);
    if (!catalogue || life.signal.aborted || !have || !weak) return;
    labelSets(have.match_sets, catalogue);
    drawKnobs();
    if (st.mode === 'weak') weak.load(); else drawResult();
    if (report) report.draw();
  }

  /** Weak spots or a query of your own: the two views of the same runs. */
  function drawMode() {
    queryBox.hidden = st.mode !== 'query';
    if (weak) weak.el.hidden = st.mode !== 'weak';
    clear(modes).append(segmented([{ value: 'weak', label: 'Weak spots', title: 'The situations that cost the most, without writing a query' }, { value: 'query', label: 'Query', title: 'Metrics for any condition you write' }],
      st.mode, (v) => showMode(v), 'View'), report ? report.el : '');
    if (report) report.draw();
  }

  /** @param {string} mode */
  function showMode(mode) {
    if (mode === st.mode) return;
    st.mode = mode;
    drawMode();
    drawKnobs();
    if (mode === 'weak') { if (weak) weak.load(); } else if (!last || setOrRunChanged(busy ? asking : last.base, base())) run();
  }

  /** The feature is off, or the store is not there: the same form as in the player. */
  function needSetup() {
    const why = !status.enabled ? 'Sensor state is switched off.' : (status.store && status.store.message) || '';
    clear(host).append(h('div', { class: 'mx' }, h('section', { class: 'mx-card mx-note', style: 'grid-column:1/-1' }, h('h3', null, 'Metrics for any selection'),
      h('p', null, 'Precision, recall and false boxes for exactly the objects you describe in SQL. It needs a sensor state store with a model run in it. ', why),
      setupForm({ status, api, buildFacts: (known) => { openFactsForm(ctx.tabState('launcher'), known); ctx.navigate('launcher'); }, close: null, saved: () => { ctx.bus.emit('reload-data'); start(); } }))));
  }

  /** The store is fine, but there is nothing to score yet. */
  function needData() {
    const waiting = have.unmatched || [];
    const item = (/** @type {boolean} */ ok, /** @type {string} */ t) => h('li', null, h('span', { class: ok ? 'ok' : 'no' }, ok ? '✓' : '○'), h('span', null, t));
    const next = !have.module ? h('p', null, have.module_message)
      : waiting.length ? [h('p', null, 'Matching compares every box of the run with the labelled objects. It adds to the store and changes nothing in it.'),
        h('div', { class: 'mx-row' }, waiting.map((/** @type {any} */ r) => h('button', { class: 'btn btn-primary', type: 'button', onclick: () => match({ run_id: r.run_id }) }, `Match ${r.run_name}`)), again())]
        : [h('p', null, 'Import the saved predictions of a model with the command line of the module, then come back:'),
          h('code', null, importCommand(status.settings))];
    clear(host).append(h('div', { class: 'mx' }, h('div', { class: 'mx-main', style: 'grid-column:1/-1' }, jobHost, h('section', { class: 'mx-card mx-note' }, h('h3', null, 'Nothing to score yet'),
      h('ul', { class: 'mx-need' }, item(true, 'a store with labelled objects'), item(have.module, 'the sensor_state module, which calculates'), item(waiting.length > 0, 'a model run in the store'), item(false, 'the run matched with the labels')),
      next, waiting.length && have.module ? null : h('div', { class: 'mx-row' }, again())))));
  }
  const again = () => h('button', { class: 'btn', type: 'button', onclick: () => start() }, 'Try again');

  /** @param {{message: string, steps: import('./metrics_logic.js').Step[]}} r */
  function problem(r) {
    clear(host).append(h('div', { class: 'mx' }, h('section', { class: 'mx-card mx-note', style: 'grid-column:1/-1', role: 'alert' }, h('h3', null, 'This cannot be shown'), h('p', null, r.message), again())));
  }

  // ------------------------------------------------------------------ ask
  let toList = false;
  /** A number or a reason was clicked: bring its list into view, once it has its rows. */
  function reveal() {
    if (!toList || list.loading()) return;
    toList = false;
    result.querySelector('.mx-list')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  /** What the answer depends on; `by` only changes the groups. */
  const base = () => JSON.stringify([st.text.trim(), st.a, [st.b, ...st.more].join(' '), st.score, st.any, st.b ? kind() : '', st.set]);
  /** Label kinds are never mixed in one number; a query that names the kind itself decides. */
  const kind = () => (st.kind && !/\blabel_kind\b/.test(st.text) ? st.kind : '');
  /** Three or more runs: one table. A complete SELECT runs on the first. */
  const many = () => st.more.length > 0 && !isSelect(st.text);
  const setOf = (/** @type {string} */ id) => (have && have.match_sets.find((/** @type {any} */ m) => m.match_set_id === id)) || {};
  const body = () => ({ text: st.text, runs: chosenRuns(st), score: st.score, distance: st.distance, any_class: st.any, by: many() ? '' : st.by, label_kind: st.b ? kind() : '', sensor_set: st.set, client: me });      // one run: the answer has every kind

  // ------------------------------------------------------------------ why: the finer split of the missed ones and the false boxes
  /** @type {{key: string, doc: any} | null} the answer of `why` for the numbers on screen (doc null: it did not come; the coarse bar stays) */ let fineAnswer = null;
  let fineAsking = '';
  /** @type {AbortController | null} */ let fineCtl = null;
  const fineKey = () => `${base()}|${kind()}|${st.distance}`;
  /** The answer of `why` when it belongs to the numbers on screen. */
  const fineDoc = () => (fineAnswer && fineAnswer.doc && fineAnswer.key === fineKey() ? fineAnswer.doc : null);
  /** Is the list of a reason taken from `why`? Only when its total is the count of the numbers on screen. */
  function fineUsable() {
    const doc = fineDoc(), a = last && last.out.answer;
    if (!doc || !a || a.kind !== 'metrics' || (st.list !== 'misses' && st.list !== 'false')) return false;
    const f = fineOf(doc, st.b && st.run === 'b' ? 1 : 0, st.list), mine = a.answers.find((/** @type {any} */ x) => x.run === (st.b && st.run === 'b' ? 1 : 0)) || a.answers[0];
    return !!f && !!mine && f.total === (st.list === 'misses' ? mine.counts.fn : mine.counts.fp);
  }
  /** @param {string} id a cause or a group */
  function whyLabel(id) {
    const doc = fineDoc(), c = doc && doc.catalogue.find((/** @type {any} */ x) => x.id === id);
    if (c) return { label: c.title, hint: c.next };
    const g = doc && doc.coarse && doc.coarse[id];
    return g ? { label: g, hint: '' } : null;
  }
  /** @param {string} id @param {boolean} swap @param {AbortSignal} signal */
  async function askFineList(id, swap, signal) {
    const b = { ...body(), label_kind: kind() };
    const out = await api.post('metrics/why', whyBody({ ...b, runs: swap ? [...b.runs].reverse() : b.runs, score: b.score }, `${me}_list`, id), signal);
    return out.answer.list;
  }
  async function askWhy() {
    const key = fineKey();
    if (many() || fineAsking === key || (fineAnswer && fineAnswer.key === key) || !last || last.out.answer.kind !== 'metrics') return;
    if (fineCtl) fineCtl.abort();
    const mine = (fineCtl = new AbortController());
    fineAsking = key;
    try {
      const out = await api.post('metrics/why', whyBody({ ...body(), label_kind: kind() }, `${me}_why`), mine.signal);
      if (mine.signal.aborted) return;
      fineAnswer = { key, doc: out.answer && out.answer.kind === 'why' ? out.answer : null };
    } catch (err) {
      if (isAbortError(err) || mine.signal.aborted) return;
      fineAnswer = { key, doc: null };                                    // no finer split: the coarse one stays, nothing is lost
    }
    fineAsking = '';
    drawResult();
  }

  async function run() {
    const my = ++seq, key = base();
    if (ctl) ctl.abort();
    ctl = new AbortController();
    busy = true;
    asking = key;
    refused = null;
    drawBar();
    drawResult();
    try {
      const out = await api.post('metrics/run', body(), ctl.signal);
      if (my !== seq) return;
      last = { out, base: key };
      if (out.answer.kind === 'metrics' && !out.answer.many) { list.renew(); askWhy(); }
    } catch (err) {
      if (my !== seq || isAbortError(err)) return;
      if (/** @type {any} */ (err).code !== 'cancelled') refused = refusal(/** @type {any} */ (err), st.text, many() ? chosenRuns(st).map((id, i) => `${LETTERS[i]} (${runLabel(setOf(id), have.match_sets)})`) : undefined);
    }
    busy = false;
    drawBar();
    drawResult();
  }

  function stop() {
    seq++;
    if (ctl) ctl.abort();
    list.stop();
    if (fineCtl) fineCtl.abort();
    fineAsking = '';
    for (const client of [me, `${me}_list`, `${me}_why`]) api.post('metrics/cancel', { client }).catch(() => {});
    busy = false;
    drawBar();
    drawResult();
  }

  /** @param {string} text @param {string} [name] */
  function setText(text, name = '') {
    st.text = sql.value = text;
    st.name = name;
    st.page = 0;
    clear(values);
    drawPurpose();
    drawQueries();
    drawKnobs();
    run();
  }

  /** @param {any} q */
  function choose(q) {
    if (st.mode !== 'query') { st.mode = 'query'; drawMode(); }
    st.by = q.by === 'distance' || q.by === 'class' ? q.by : st.by;
    st.list = st.why = '';
    setText(q.text, q.name);
  }

  /** @param {import('./metrics_logic.js').Step} s */
  function step(s) {
    if (s.do === 'distance') setDistance(s.value);
    else if (s.do === 'score') { st.score = s.value; drawKnobs(); run(); }
    else if (s.do === 'text') setText(s.value);
    else if (s.do === 'match') match(s.value);
    else if (s.do === 'facts') { st.side = 'facts'; drawSide(); }
    else if (s.do === 'settings') ctx.navigate('settings');
    else run();
  }

  /** @param {number} d */
  function setDistance(d) {
    if (d === st.distance && !refused) return;
    st.distance = d;
    drawKnobs();
    run();
  }

  // ------------------------------------------------------------------ match again
  /** @param {{match_set_id?: string, run_id?: string, evaluation_range?: any, to_compare?: boolean}} what */
  async function match(what) {
    try { follow(await api.post('metrics/match', what)); } catch (err) { toast(refusal(/** @type {any} */ (err), '').message, 'error'); }
  }

  /** Follow a matching until it ends; then its match set replaces the one of the same run. @param {any} first */
  async function follow(first) {
    const end = await followMatch(api, first, (j) => { job = j; drawJob(); }, life.signal);
    if (!end || end.state !== 'done') return;
    toast(job.note ? `Matched, with a note: ${job.note}` : 'Matched. The numbers are calculated again.', job.note ? 'warn' : 'info');
    const old = have ? have.match_sets : [], next = await api.get('metrics', undefined, life.signal).catch(() => null);
    const made = next && next.match_sets.find((/** @type {any} */ m) => m.match_set_id === job.match_set_id);
    if (made) replaceRuns(st, (id) => ((old.find((/** @type {any} */ m) => m.match_set_id === id) || {}).run_id === made.run_id ? made.match_set_id : id));
    job = null;
    drawJob();
    if (!life.signal.aborted) start();
  }

  function drawJob() {
    clear(jobHost);
    if (!job || job.state === 'done' || job.state === 'idle') return;
    const running = job.state === 'running';
    jobHost.append(h('section', { class: 'mx-card mx-job', role: 'status' }, ...(running ? runningMatch(api, job) : [h('span', null, job.message), h('span', { class: 'spacer' }),
      h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { job = null; drawJob(); } }, 'Close')])));
  }

  // ------------------------------------------------------------------ to the player
  /** Show a row in the Sensor Player: recording, frame, object, and the box when it has one. @param {any} row @param {string} [what] misses | false | hits | edge */
  function open(row, what = '') {
    const run_ = have.match_sets.find((/** @type {any} */ m) => m.match_set_id === (st.b && st.run === 'b' ? st.b : st.a)) || {};
    ctx.tabState('player').sensorStateOpen = { recording_key: row.recording_key, frame_index: row.frame_index ?? null, time_ns: row.time_ns ?? null, object_key: row.object_key || null, prediction_key: row.prediction_key || null,
      run_id: run_.run_id, run_name: run_.run_name, what, score: row.score ?? null, class: row.class || '' };
    ctx.navigate('player', { playing: false });
  }

  // ------------------------------------------------------------------ left: queries and facts
  const listing = h('div', { class: 'mx-listing' });
  function drawSide() {
    const search = /** @type {HTMLInputElement} */ (h('input', { class: 'input mx-find', type: 'search', value: find, placeholder: st.side === 'facts' ? 'Find a fact' : 'Find a query', 'aria-label': 'Find' }));
    search.addEventListener('input', () => { find = search.value; drawQueries(); });
    search.addEventListener('keydown', (e) => e.stopPropagation());
    clear(side).append(segmented([{ value: 'queries', label: 'Queries' }, { value: 'facts', label: 'Facts', title: 'What a condition can use' }], st.side, (v) => { st.side = v; find = ''; drawSide(); }, 'Queries or facts'), search, listing);
    drawQueries();
  }

  function drawQueries() {
    clear(listing);
    if (st.side === 'facts') { drawFacts(); return; }
    const hits = findQueries(queries, find);
    const group = (/** @type {string} */ title, /** @type {any[]} */ qs) => (qs.length ? [h('div', { class: 'mx-sub' }, title), qs.map((q) => h('div', { class: `mx-q${q.name === st.name ? ' on' : ''}` },
      h('button', { type: 'button', title: `${q.purpose}\n\n${q.text}`, onclick: () => choose(q) }, q.title),
      q.kind === 'condition' ? h('button', { type: 'button', class: 'mx-and', title: 'Add to the condition with AND', 'aria-label': `Add ${q.title} with AND`, onclick: () => setText(andText(isSelect(sql.value) ? '' : sql.value, q.text)) }, '+ and') : null))] : []);
    listing.append(...[...group('Saved', hits.filter((q) => q.own)), ...group('Examples', hits.filter((q) => !q.own && q.kind === 'condition')), ...group('Tables', hits.filter((q) => !q.own && q.kind === 'select'))].flat());
    if (!hits.length) listing.append(h('p', { class: 'mx-foot' }, queries.length ? 'No query fits.' : 'The folder commands/queries is empty.'));
  }

  async function drawFacts() {
    if (!facts) {
      listing.append(h('p', { class: 'mx-foot' }, factsFailed || 'Reading the facts …'));
      if (factsFailed) return;
      factsFailed = '…';
      try { facts = (await api.post('metrics/columns', { runs: [st.a], client: `${me}_facts` }, life.signal)).columns; factsFailed = ''; } catch (err) { if (isAbortError(err)) return; factsFailed = refusal(/** @type {any} */ (err), '').message; }
      if (st.side === 'facts') drawQueries();
      return;
    }
    const words = find.toLowerCase();
    for (const [of, title, hint] of FACT_GROUPS) {
      const some = facts.filter((f) => f.of === of && !HIDE.has(f.name) && `${f.name} ${fullName(f.name, '')}`.toLowerCase().includes(words)).sort((a, b) => a.name.localeCompare(b.name));
      if (some.length) listing.append(h('div', { class: 'mx-sub', title: hint || null }, title), hint ? h('p', { class: 'mx-foot', style: 'margin:0 8px 3px' }, hint) : '', ...some.map((f) => {
        const d = docs.get(f.name) || {};
        return h('button', { class: 'mx-fact', type: 'button', title: factMeaning(f.name, d.meaning), onclick: () => insert(f) }, h('span', null, f.name), h('small', null, f.type === 'BOOLEAN' ? 'yes / no' : f.type === 'VARCHAR' ? 'text' : d.unit || ''));
      }));
    }
    if (!listing.childNodes.length) listing.append(h('p', { class: 'mx-foot' }, 'No fact fits.'));
  }

  /** @param {string} text */
  function write(text) {
    const r = insertAt(sql.value, sql.selectionStart ?? sql.value.length, sql.selectionEnd ?? sql.value.length, text);
    st.text = sql.value = r.value;
    st.name = '';
    sql.focus();
    sql.setSelectionRange(r.caret, r.caret);
    drawPurpose();
    drawBar();
  }

  /** Insert a fact; for a text the most frequent values are offered. @param {{name: string, type: string}} f */
  async function insert(f) {
    write(f.name);
    clear(values);
    if (f.type !== 'VARCHAR') return;
    try {
      const v = ((await api.get('values', { column: f.name }, life.signal)).values || []).filter((/** @type {any} */ x) => typeof x.value === 'string').slice(0, 12);
      clear(values).append(...v.map((/** @type {any} */ x) => h('button', { type: 'button', title: `${count(x.count ?? 0, 'object')}`, onclick: () => { write(`= '${x.value.replace(/'/g, "''")}'`); clear(values); } }, String(plainValue(x.value)))));
    } catch { /* the name is there; its values are only a help */ }
  }

  // ------------------------------------------------------------------ right: query, runs, limits
  function drawPurpose() {
    const q = queries.find((x) => x.name === st.name), table = isSelect(st.text);
    clear(purpose).append(...(q ? [h('b', null, q.title), q.purpose ? `: ${q.purpose}` : ''] : !st.text.trim() ? ['Everything is selected. Pick a query, or write a condition as after WHERE.'] : [table ? 'A complete SELECT: its table is shown.' : 'Your condition: metrics for exactly these objects and boxes.']));
    if (q && q.read) purpose.title = q.read.replace(/\(--list false\)\s*/g, ''); else purpose.removeAttribute('title');
  }

  /** The choice of the runs changed: everything about them is drawn and calculated again. */
  function runsChanged() {
    facts = null;
    factsFailed = '';
    drawBar();
    drawKnobs();
    drawQueries();
    if (report) report.draw();
    run();
  }

  function drawBar() {
    const active = document.activeElement, held = active && bar.contains(active) ? active.getAttribute('aria-label') : '';
    const sets = have.match_sets, table = isSelect(st.text), changed = busy ? asking !== base() : !!last && last.base !== base();
    const pick = (/** @type {'a' | 'b'} */ k, /** @type {string} */ label) => {
      const s = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': label, onchange: () => { chooseRun(st, k, s.value); runsChanged(); } },
        k === 'b' ? h('option', { value: '' }, 'no comparison') : null, sets.filter((/** @type {any} */ m) => k === 'a' || m.match_set_id !== st.a).map((/** @type {any} */ m) => h('option', { value: m.match_set_id }, runLabel(m, sets)))));
      s.value = st[k];
      return h('label', { class: 'mx-field' }, label, s);
    };
    const ids = chosenRuns(st), free = sets.filter((/** @type {any} */ m) => !ids.includes(m.match_set_id));
    const options = (/** @type {any[]} */ of) => of.map((m) => h('option', { value: m.match_set_id }, runLabel(m, sets)));
    /** Of three or more: one from B on, with the way to take it out. @param {string} id @param {number} i */
    const other = (id, i) => {
      const s = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': `Run ${LETTERS[i]}`, onchange: () => { setRunAt(st, i, s.value); runsChanged(); } }, options(sets.filter((/** @type {any} */ m) => m.match_set_id === id || free.includes(m)))));
      s.value = id;
      return h('span', { class: 'mx-field' }, h('label', { class: 'mx-field' }, LETTERS[i], s), h('button', { class: 'btn btn-icon', type: 'button', title: 'Remove', 'aria-label': `Remove ${LETTERS[i]}`, onclick: () => { removeRun(st, id); runsChanged(); } }, '×'));
    };
    const add = () => {
      const s = /** @type {HTMLSelectElement} */ (h('select', { class: 'select mx-add', 'aria-label': 'Add a model', title: 'One more model in the same table', onchange: () => { if (s.value) { setRunAt(st, ids.length, s.value); runsChanged(); } } }, h('option', { value: '' }, '+ Model'), options(free)));
      return h('span', { class: 'mx-field' }, s);
    };
    clear(bar).append(h('button', { class: 'btn btn-primary', type: 'button', title: 'Ctrl+Enter', onclick: run }, 'Run'), busy ? h('button', { class: 'btn', type: 'button', onclick: stop }, 'Stop') : '',
      changed ? h('span', { class: 'mx-field' }, 'changed, not run yet') : '', h('span', { class: 'grow' }), pick('a', st.b ? 'Run A' : 'Run'), ...(table ? [] : st.more.length ? ids.slice(1).map((id, i) => other(id, i + 1)) : [pick('b', 'compare with')]),
      !table && st.b && !st.back && free.length && ids.length < MAX_MODELS ? add() : '',
      h('button', { class: 'btn', type: 'button', disabled: !st.text.trim(), 'aria-expanded': String(saving), onclick: () => { saving = !saving; drawSave(); } }, 'Save query …'),
      ...(have.unmatched || []).slice(0, 3).map((/** @type {any} */ r) => h('span', { class: 'mx-field', style: 'flex-basis:100%;justify-content:end' }, `${r.run_name} is not matched yet.`,
        h('button', { class: 'mx-link', type: 'button', onclick: () => match({ run_id: r.run_id }) }, 'Match it'))));
    progress.classList.toggle('on', busy);
    if (held) /** @type {HTMLElement | undefined} */ ([...bar.querySelectorAll('[aria-label]')].find((x) => x.getAttribute('aria-label') === held) || bar.querySelector('.mx-add') || bar.querySelector('select'))?.focus();      // drawn again under the keyboard
  }

  function drawKnobs() {
    const set = have.match_sets.find((/** @type {any} */ m) => m.match_set_id === st.a) || {}, asked = many() ? chosenRuns(st).map(setOf) : [set], low = Math.max(...asked.map((m) => m.lowest_score ?? 0)), rule = set.score_limit ?? 0.3, table = isSelect(st.text);
    const all = [...new Set([...DISTANCES, ...(set.distances || [])])].sort((a, b) => a - b), now = st.score ?? rule;
    const range = /** @type {HTMLInputElement} */ (h('input', { class: 'range', type: 'range', min: '0', max: '1', step: '0.05', value: String(now), 'aria-label': 'Score limit' }));
    const box = /** @type {HTMLInputElement} */ (h('input', { class: 'num', type: 'number', min: String(low), max: '1', step: '0.05', value: String(now), 'aria-label': 'Score limit, as a number' }));
    const take = (/** @type {string} */ v) => { const x = Math.min(1, Math.max(low, Number(v))); if (v.trim() === '' || !Number.isFinite(x) || x === now) { drawKnobs(); return; } st.score = x; drawKnobs(); run(); };
    range.addEventListener('input', () => { box.value = range.value; });
    range.addEventListener('change', () => take(range.value));
    box.addEventListener('change', () => take(box.value));
    box.addEventListener('keydown', (e) => e.stopPropagation());
    clear(knobs).append(
      h('span', { class: 'mx-field', title: 'How close a box must be to an object to count as found' }, 'Within', segmented(all.map((d) => ({ value: String(d), label: `${d} m`, title: asked.every((m) => (m.distances || []).includes(d)) ? '' : 'not matched with this distance yet' })), String(st.distance), (v) => setDistance(Number(v)), 'Match distance')),
      h('label', { class: 'mx-field', title: `Boxes under this score do not count. The run stored scores from ${low}.` }, 'Score ≥', range, box),
      st.score !== null ? h('button', { class: 'mx-link', type: 'button', onclick: () => { st.score = null; drawKnobs(); run(); } }, `back to ${rule}`) : '',
      set.any_class && !table ? h('label', { class: 'mx-field', title: 'A box of another class also counts as found' }, h('input', { type: 'checkbox', checked: st.any, onchange: (/** @type {Event} */ e) => { st.any = /** @type {HTMLInputElement} */ (e.target).checked; run(); } }), 'any class') : '',
      h('span', { class: 'grow' }),
      ...setField(() => { drawKnobs(); run(); }),
      (!table && kindField(() => { drawKnobs(); if (st.b || busy) run(); else { list.renew(); drawResult(); } })) || '');
  }

  /** The switch between automatic and manual labels, null when the store has one kind. @param {() => void} changed */
  function kindField(changed) {
    return kinds.length > 1 ? h('span', { class: 'mx-field', title: 'How the labels were made. The two kinds are never mixed in one number.' }, 'Labels',
      segmented(kinds.map((k) => ({ value: k, label: k === 'auto' ? 'automatic' : k })), st.kind, (v) => { st.kind = v; changed(); }, 'Kind of labels')) : null;
  }

  /** The dropdown "Sensor set" with its help (and its help text, hidden until asked); on an old store one sentence and the way to the scene facts instead. @param {() => void} changed @returns {any[]} */
  function setField(changed) {
    if (sets && sets.parts === false) return [oldStoreNote(() => { openFactsForm(ctx.tabState('launcher'), { store: status.settings.store_folder, data: status.settings.dataset_folder, split: status.settings.split }); ctx.navigate('launcher'); })];
    if (!sets || !sets.sets.length) return [];
    const help = helpButton(sets, st.set);
    return [h('span', { class: 'mx-field mx-setfield', title: 'Which sensors count when an object is asked about' }, h('label', null, 'Sensor set '),
      setSelect(sets, st.set, (v) => { st.set = v; changed(); }), help.button), help.box];
  }

  /** @param {string} [message] @param {boolean} [replace] */
  function drawSave(message = '', replace = false) {
    clear(saveHost);
    if (!saving) return;
    const old = queries.find((q) => q.name === st.name && q.own);
    const title = /** @type {HTMLInputElement} */ (h('input', { class: 'input', value: saveHost.dataset.title || (old && old.title) || '', maxlength: '100', placeholder: 'Cars in my lane' }));
    const about = /** @type {HTMLInputElement} */ (h('input', { class: 'input', value: saveHost.dataset.about || (old && old.purpose) || '', maxlength: '300', placeholder: 'what it is for (optional)' }));
    const where = h('p', null);
    const tell = () => { saveHost.dataset.title = title.value; saveHost.dataset.about = about.value; const n = fileName(title.value); where.textContent = message || (n ? `Saved as commands/queries/${n}.sql; the command line reads it too.` : 'Give it a title.'); };
    title.addEventListener('input', () => { message = ''; tell(); });
    about.addEventListener('input', tell);
    const go = async (/** @type {boolean} */ overwrite) => {
      const name = fileName(title.value);
      if (!name) { title.focus(); return; }
      try {
        queries = (await api.post('metrics/queries', { name, title: title.value, purpose: about.value, text: st.text, by: st.by === 'recording_key' ? '' : st.by, overwrite })).queries;
        st.name = name;
        saving = false;
        delete saveHost.dataset.title;
        delete saveHost.dataset.about;
        toast(`Saved: ${title.value}`);
        drawSave();
        drawPurpose();
        drawQueries();
        drawBar();
      } catch (err) { const e = /** @type {any} */ (err); drawSave(String(e.message), !!(e.details && e.details.own)); }
    };
    const form = h('form', { class: 'mx-save', onsubmit: (/** @type {Event} */ e) => { e.preventDefault(); go(false); } }, h('label', null, 'Title', title), h('label', null, 'Purpose', about),
      h('button', { class: 'btn btn-primary', type: 'submit' }, 'Save'), replace ? h('button', { class: 'btn', type: 'button', onclick: () => go(true) }, 'Replace it') : h('button', { class: 'btn', type: 'button', onclick: () => { saving = false; drawSave(); } }, 'Cancel'), where);
    form.addEventListener('keydown', (e) => e.stopPropagation());
    saveHost.append(form);
    tell();
    if (!message) title.focus();
  }

  // ------------------------------------------------------------------ the answer
  function drawResult() {
    const same = !!last && last.base === base();
    let doc = last && forKind(last.out.answer, kind());
    if (doc && same && doc.kind === 'metrics' && doc.operating_point.distance_m !== st.distance) doc = atDistance(doc, st.distance) || doc;
    const fits = !!doc && same && (doc.kind === 'table' || doc.operating_point.distance_m === st.distance);
    clear(result).classList.remove('mx-old');
    clear(pairHost).append(st.back && !isSelect(st.text) ? h('section', { class: 'mx-card mx-job' }, h('span', null, `Counted on what these two cover; the table used all ${st.back.more.length + 2}.`), h('span', { class: 'spacer' }),
      h('button', { class: 'btn btn-sm', type: 'button', onclick: () => { closePair(st); runsChanged(); } }, 'Back to the table')) : '');
    if (refused) {
      const r = refused;
      result.append(h('section', { class: 'mx-card mx-note', role: 'alert' }, h('h3', null, 'This did not run'), h('p', null, r.message),
        h('div', { class: 'mx-row' }, r.steps.map((s, i) => h('button', { class: `btn${i ? '' : ' btn-primary'}`, type: 'button', onclick: () => step(s) }, s.label)))));
      return;
    }
    if (!doc) { result.append(h('p', { class: 'mx-purpose' }, busy ? 'Calculating …' : 'Press Run.')); return; }
    result.classList.toggle('mx-old', busy && !fits);                    // numbers of another query are never shown as if they were the new ones
    if (doc.kind === 'table') { result.append(h('div', { class: 'mx-truth', style: 'margin:0 0 6px' }, chip(doc.sensor_set)), selectCard(doc.table, open)); return; }
    const ids = chosenRuns(st), known = (/** @type {any} */ r, /** @type {string} */ k) => r[k] && have && have.match_sets.find((/** @type {any} */ m) => m[k] === r[k]);
    const chosen = doc.runs.map((/** @type {any} */ r, /** @type {number} */ i) => known(r, 'match_set_id') || known(r, 'run_id') || (same ? setOf(ids[i]) : {}));      // of the answer: it can still be the one before
    const table = doc.many && same && !busy;
    const cards = resultCards({ who: chosen.map((/** @type {any} */ m) => m.who || ''), names: chosen.map((/** @type {any} */ m, /** @type {number} */ i) => m.label || (doc.many ? doc.runs[i].run_name : '')), setChosen: !!st.set, doc, synthetic: last ? last.out.synthetic : [], kind: kind(), by: st.by, list: st.list, why: st.why, run: st.run, fine: same ? fineDoc() : null, act: {
      list: (k, why, of) => { if (of && of !== st.run) { st.run = of; list.renew(); } list.show(k, why); toList = true; drawResult(); reveal(); },
      distance: setDistance, near: () => setText(andText(st.text, 'distance_m < 40')), by: (v) => { st.by = v; run(); }, text: setText, match: () => match({ match_set_id: st.a }), open,
      range: (metres, i) => match({ match_set_id: ids[i], ...(metres === null ? {} : { evaluation_range: metres }) }),
      ...(table ? { pair: (/** @type {number} */ i) => { openPair(st, ids[i]); runsChanged(); }, first: (/** @type {number} */ i) => { makeFirst(st, ids[i]); runsChanged(); } } : {}),
    } });
    if (!doc.partial && !doc.many && cards.length > 1) cards.splice(doc.comparison ? 2 : cards.length - 1, 0, list.card(doc));
    result.append(...cards);
    if (same && !busy) askWhy();
  }

  start();
  return {
    unmount() {
      life.abort();
      document.documentElement.toggleAttribute('data-metrics-view', false);
      if (busy) stop();
      if (fineCtl) fineCtl.abort();
      if (weak) weak.unmount();
      if (report) report.unmount();
      seq++;
      list.stop();
    },
  };
}
