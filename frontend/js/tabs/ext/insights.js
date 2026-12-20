// @ts-check
/**
 * Insights & AI tab (extension 'insights', backend /api/x/insights/...).
 * - Studies: catalogue filtered by category / requirement / text, applicability for the current run, run all / selected.
 * - Findings: ranked by severity with evidence level, metrics, evidence JSON and deep links into the other tabs.
 * - Prompts: the prompt library (knowledge/prompts) with placeholders filled from the current run and selection.
 * - Label review: the suspicious GT boxes of the run (backend studies/labels.py: double labels, class flips, size jumps,
 *   track breaks / gaps, outlier sizes, velocity, outside the BEV, no sensor point inside), filterable by reason and
 *   score, downloadable as CSV, each row a deep link to the box.
 * - Chat: build the context (run, findings, selection evidence, doc excerpts), show and edit it, send it to the local
 *   AI endpoint through the backend proxy; the exact context used is shown with every answer.
 * Needs the real backend (not available in mock mode).
 */
import { h, clear, downloadBlob } from '../../core/util.js';
import { card, kv, badge, empty, errorBox, loading, selectEl, segmented, chips, toast } from '../../components/ui.js';
import { DataTable } from '../../components/DataTable.js';
import {
  SEVERITIES, filterStudies, filterFindings, severityCounts, fillTemplate, placeholderValues, selectionFromState,
  healthStatus, filterPrompts, isDeepLink, extractPlaceholders, filterLabelRows, labelsCsv, reasonChips, labelSummary,
} from './insights_logic.js';
import { InsightsApi } from './insights_api.js';
import { jobProgressText } from '../../api/jobs.js';
import { createSplit } from '../../components/SplitPane.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const STYLE_ID = 'insights-style';
const CSS = `
.insights { display:flex; flex-direction:column; height:100%; min-height:0; }
.insights .ins-bar { display:flex; gap:8px; align-items:center; padding:6px 10px; border-bottom:1px solid var(--border); flex-wrap:wrap; }
.insights .ins-body { flex:1; min-height:0; overflow:auto; padding:10px; }
.insights .ins-split { display:grid; grid-template-columns: minmax(320px, 1.2fr) minmax(300px, 1fr); gap:10px; align-items:start; }
.insights .ins-split.ins-split-on { display:block; }
.insights .ins-split-on .split-a { padding-right:5px; }
.insights .ins-split-on .split-b { padding-left:5px; }
.insights .ins-list { max-height: calc(100vh - 220px); overflow:auto; border:1px solid var(--border); border-radius:var(--radius); }
.insights .ins-row { display:grid; grid-template-columns: 22px 1fr auto; gap:6px; padding:4px 6px; border-bottom:1px solid var(--border); cursor:pointer; align-items:center; }
.insights .ins-row:hover, .insights .ins-row.on { background: var(--bg-3); }
.insights .ins-row .ins-id { font-family: var(--mono, monospace); font-size: var(--fs-xs); color: var(--text-dim); }
.insights .ins-row.na { opacity: .55; }
.insights .ins-finding { border:1px solid var(--border); border-left-width:4px; border-radius:var(--radius); padding:6px 8px; margin-bottom:6px; background: var(--bg-2); }
.insights .ins-finding.sev-high { border-left-color: var(--err, #e5484d); }
.insights .ins-finding.sev-medium { border-left-color: var(--warn, #f5a524); }
.insights .ins-finding.sev-low { border-left-color: var(--accent); }
.insights .ins-finding.sev-info { border-left-color: var(--border-strong); }
.insights .ins-finding h4 { margin:2px 0; font-size: var(--fs-md, 13px); }
.insights .ins-meta { display:flex; gap:6px; align-items:center; flex-wrap:wrap; font-size: var(--fs-xs); color: var(--text-dim); }
.insights .ins-ex a { display:inline-block; margin-right:10px; font-size: var(--fs-sm); }
.insights pre.ins-json { max-height: 260px; overflow:auto; font-size: var(--fs-xs); background: var(--bg-1, rgba(0,0,0,.2)); padding:6px; border-radius: var(--radius); white-space: pre-wrap; }
.insights textarea.ins-text { width:100%; box-sizing:border-box; font-family: var(--mono, monospace); font-size: var(--fs-sm); background: var(--bg-1, transparent); color: var(--text); border:1px solid var(--border-strong); border-radius: var(--radius); padding:6px; }
.insights .ins-answer { white-space: pre-wrap; line-height: 1.45; }
.insights .ins-msg { border:1px solid var(--border); border-radius: var(--radius); padding:6px 8px; margin-bottom:6px; }
.insights .ins-msg.user { background: var(--bg-3); }
.insights .ins-ph { display:grid; grid-template-columns: 120px 1fr; gap:4px 8px; align-items:center; margin:6px 0; }
.insights .ins-ph input { width:100%; box-sizing:border-box; }
.insights input.ins-search { min-width: 220px; }
`;

function ensureStyle() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.append(h('style', { id: STYLE_ID }, CSS));
}

/** @param {any} v */
const pretty = (v) => JSON.stringify(v, null, 1);

/** @param {string} sev */
function sevBadge(sev) {
  const kind = sev === 'high' ? 'fp' : sev === 'medium' ? 'warn' : sev === 'low' ? 'hyp' : 'neutral';
  return badge(sev, kind);
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  ensureStyle();
  const ts = ctx.tabState('insights');
  ts.view = ts.view || 'studies';
  ts.studyFilter = ts.studyFilter || { category: 'all', text: '', requirement: 'all', onlyApplicable: false, kind: 'all' };
  ts.findFilter = ts.findFilter || { severities: ['high', 'medium', 'low'], category: 'all', level: 'all', text: '' };
  ts.promptFilter = ts.promptFilter || { category: 'all', text: '' };
  ts.selectedStudies = ts.selectedStudies || [];
  ts.labelFilter = ts.labelFilter || { reasons: [], minScore: 1 };
  ts.chat = ts.chat || { question: '', context: '', contextInfo: null, history: [], promptId: null, includeDocs: true };

  const api = new InsightsApi(ctx.client.base || '');
  const bar = h('div', { class: 'ins-bar' });
  const body = h('div', { class: 'ins-body' });
  root.append(h('div', { class: 'tab insights' }, bar, body));
  let alive = true;
  /** @type {any} */ let catalogue = null;
  /** @type {any} */ let applicability = null;
  /** @type {any} */ let prompts = null;
  /** @type {any} */ let health = null;
  /** @type {any} */ let profile = null;
  /** @type {string | null} */ let detailStudy = ts.detailStudy || null;
  /** @type {any} */ let selPrompt = null;

  const mock = ctx.client.mode === 'mock';

  // Layouts add-on: with layouts on, the list / detail panes sit in a split whose divider is saved in the layout (ctx.layout('insights')); off: the old grid
  const lay = ctx.layout ? ctx.layout('insights') : null;
  /** @param {string} name @param {number} dflt @param {HTMLElement} a @param {HTMLElement} b */
  const splitView = (name, dflt, a, b) => {
    if (!lay || !lay.enabled) return h('div', { class: 'ins-split' }, a, b);
    const sp = createSplit({ first: a, second: b, direction: 'row', fraction: lay.split(name, dflt), defaultFraction: dflt, min: 0.2, max: 0.8,
      label: 'List and detail: resize', onCommit: (f) => lay.setSplit(name, f) });
    return h('div', { class: 'ins-split ins-split-on' }, sp.el);
  };

  const renderBar = () => {
    clear(bar);
    const hs = healthStatus(health);
    bar.append(
      segmented([
        { value: 'studies', label: `Studies${catalogue ? ` (${catalogue.count})` : ''}` },
        { value: 'findings', label: `Findings${ts.doc ? ` (${ts.doc.ranked_findings.length})` : ''}` },
        { value: 'labels', label: `Label review${ts.labels && ts.labels.doc && ts.labels.run === ctx.store.getState().run ? ` (${ts.labels.doc.n_flagged})` : ''}`, title: 'Suspicious GT labels of this run' },
        { value: 'prompts', label: `Prompts${prompts ? ` (${prompts.count})` : ''}` },
        { value: 'chat', label: 'Chat' },
      ], ts.view, (v) => { ts.view = v; renderBar(); render(); }, 'Insights view'),
      h('span', { style: 'flex:1' }),
      h('span', { class: 'hint', style: 'margin:0' }, `run ${ctx.store.getState().run || '—'}${ctx.store.getState().runB ? ` vs ${ctx.store.getState().runB}` : ''}`),
      badge(hs.text, hs.kind, hs.title),
      h('button', { class: 'btn btn-sm', title: 'Re-check the AI endpoint', onclick: () => checkHealth() }, '↻'),
    );
  };

  const checkHealth = async () => {
    health = null;
    renderBar();
    try { health = await api.health(); } catch (e) { health = { ok: false, error: String(/** @type {any} */ (e).message || e) }; }
    if (alive) renderBar();
  };

  const loadBase = async () => {
    const s = ctx.store.getState();
    try {
      const [cat, pr] = await Promise.all([catalogue || api.studies(), prompts || api.prompts()]);
      catalogue = cat;
      prompts = pr;
      applicability = s.run ? await api.applicable(s.run, s.runB) : null;
      profile = s.run ? await ctx.data.serverProfile(s.run) : null;
      if (s.run && (!ts.doc || ts.doc.run !== s.run || (ts.doc.run_b || null) !== (s.runB || null))) {
        ts.doc = await api.results(s.run, s.runB, thresholds()).catch(() => null);
      }
    } catch (e) {
      if (!alive) return;
      clear(body);
      body.append(errorBox(e, () => loadBase()));
      return;
    }
    if (alive) { renderBar(); render(); }
  };

  const thresholds = () => {
    const f = ctx.store.getState().filters;
    return { score_thr: f.scoreThr, dist_thr: f.distThr };
  };

  // ------------------------------------------------------------------ studies view
  const runStudies = async (/** @type {string[] | null} */ ids, /** @type {string | null} */ category) => {
    const s = ctx.store.getState();
    if (!s.run) { toast('Choose a run first', 'warn'); return; }
    clear(body);
    const what = `Running ${ids ? ids.length : category ? `category ${category}` : 'all'} studies on ${s.run}`;
    const ld = loading(`${what}…`);
    body.append(ld);
    try {
      // W32: a background job on the server; its progress (studies done / total) replaces the loading text
      const doc = await api.run({ run: s.run, run_b: s.runB && s.runB !== s.run ? s.runB : null, ids, categories: category ? [category] : null, params: thresholds() },
        { onJob: (/** @type {any} */ j) => { if (ld.lastChild) ld.lastChild.textContent = `${what}: ${jobProgressText(j).replace(' chunks', ' studies')}`; } });
      // merge with what was already shown for the same run
      ts.doc = await api.results(s.run, s.runB && s.runB !== s.run ? s.runB : null, thresholds()).catch(() => doc);
      toast(`${doc.summary.studies} studies: ${doc.summary.status.ok} ok, ${doc.summary.status.skipped} skipped, ${doc.summary.status.error} errors (${doc.seconds}s${doc.cached ? `, ${doc.cached} cached` : ''})`);
      ts.view = 'findings';
    } catch (e) {
      clear(body);
      body.append(errorBox(e));
      return;
    }
    renderBar();
    render();
  };

  const studiesView = () => {
    if (!catalogue) return loading('Loading the study catalogue…');
    const f = ts.studyFilter;
    const cats = [{ value: 'all', label: 'All categories' }, ...catalogue.categories.map((/** @type {any} */ c) => ({ value: c.id, label: `${c.title} (${c.count})` }))];
    const reqs = new Set();
    for (const s of catalogue.studies) for (const r of s.requires) reqs.add(r);
    const list = filterStudies(catalogue.studies, { ...f, applicability: applicability && applicability.studies });
    const sel = new Set(ts.selectedStudies);
    const resultById = new Map(((ts.doc && ts.doc.results) || []).map((/** @type {any} */ r) => [r.study_id, r]));
    const search = /** @type {HTMLInputElement} */ (h('input', { class: 'num ins-search', type: 'search', placeholder: 'search id / title / text', value: f.text }));
    search.addEventListener('input', () => { f.text = search.value; renderList(); });
    const listHost = h('div', { class: 'ins-list' });
    const detailHost = h('div');
    const renderList = () => {
      clear(listHost);
      const items = filterStudies(catalogue.studies, { ...f, applicability: applicability && applicability.studies });
      countEl.textContent = `${items.length} of ${catalogue.count} studies`;
      for (const s of items.slice(0, 800)) {
        const a = applicability && applicability.studies[s.id];
        const r = resultById.get(s.id);
        const cb = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: sel.has(s.id), 'aria-label': `select ${s.id}` }));
        cb.addEventListener('click', (e) => e.stopPropagation());
        cb.addEventListener('change', () => { if (cb.checked) sel.add(s.id); else sel.delete(s.id); ts.selectedStudies = Array.from(sel); selCount.textContent = `${sel.size} selected`; });
        const status = r ? (r.status === 'ok' ? badge(r.findings.length ? r.findings[0].severity : 'ok', r.findings.length && r.findings[0].severity === 'high' ? 'fp' : 'neutral') : badge(r.status, r.status === 'error' ? 'fp' : 'neutral', r.reason))
          : a && !a.applicable ? badge('n/a', 'neutral', a.reason) : null;
        listHost.append(h('div', {
          class: `ins-row ${detailStudy === s.id ? 'on' : ''} ${a && !a.applicable ? 'na' : ''}`,
          title: a && !a.applicable ? `skipped: ${a.reason}` : s.description,
          onclick: () => { detailStudy = s.id; ts.detailStudy = s.id; renderList(); renderDetail(); },
        }, cb, h('div', null, h('div', null, s.title), h('div', { class: 'ins-id' }, `${s.id} · ${s.category}${s.template ? ' · template' : ''}`)), status));
      }
      if (items.length > 800) listHost.append(h('div', { class: 'hint', style: 'padding:6px' }, `${items.length - 800} more; refine the filter`));
    };
    const renderDetail = () => {
      clear(detailHost);
      const s = catalogue.studies.find((/** @type {any} */ x) => x.id === detailStudy);
      if (!s) { detailHost.append(empty('Select a study', 'Click a row to see what it computes, how to read it and what to do next.')); return; }
      const a = applicability && applicability.studies[s.id];
      const r = resultById.get(s.id);
      detailHost.append(card(s.title, h('div', null,
        kv([
          ['id', h('span', { class: 'mono' }, s.id)], ['category', s.category], ['requires', s.requires.join(', ') || '—'],
          ['applicable', a ? (a.applicable ? 'yes' : `no — ${a.reason}`) : '—'], ['parameters', Object.keys(s.params).length ? JSON.stringify(s.params) : '—'],
          ['refs', s.refs.join(', ') || '—'], ['template', s.template || 'hand-written'],
        ]),
        h('p', null, s.description),
        s.how_to_read ? h('div', null, h('b', null, 'How to read: '), s.how_to_read) : null,
        s.next_steps ? h('div', { style: 'margin-top:4px' }, h('b', null, 'What to do next: '), s.next_steps) : null,
        h('div', { style: 'margin-top:8px; display:flex; gap:6px' },
          h('button', { class: 'btn btn-primary btn-sm', onclick: () => runStudies([s.id], null) }, 'Run this study'),
          r ? h('span', { class: 'hint' }, `last: ${r.status}${r.reason ? ` (${r.reason})` : ''}, ${r.findings.length} findings, ${r.ms} ms`) : null),
        r && r.findings.length ? h('div', { style: 'margin-top:8px' }, ...r.findings.map((/** @type {any} */ x) => findingCard({ ...x, study_id: s.id, category: s.category }))) : null,
      ), { kind: 'observation' }));
    };
    const countEl = h('span', { class: 'hint', style: 'margin:0' });
    const selCount = h('span', { class: 'hint', style: 'margin:0' }, `${sel.size} selected`);
    const onlyApp = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: f.onlyApplicable }));
    onlyApp.addEventListener('change', () => { f.onlyApplicable = onlyApp.checked; renderList(); });
    const toolbar = h('div', { class: 'ins-bar', style: 'border:0; padding:0 0 8px 0' },
      selectEl(cats, f.category, (v) => { f.category = v; renderList(); }, { 'aria-label': 'category' }),
      selectEl([{ value: 'all', label: 'Any requirement' }, { value: 'none', label: 'No requirement' }, ...Array.from(reqs).sort().map((r) => ({ value: String(r), label: `needs ${r}` }))], f.requirement, (v) => { f.requirement = v; renderList(); }, { 'aria-label': 'requirement' }),
      selectEl([{ value: 'all', label: 'Hand-written + templates' }, { value: 'hand', label: 'Hand-written' }, { value: 'template', label: 'Templates' }], f.kind, (v) => { f.kind = /** @type {any} */ (v); renderList(); }, { 'aria-label': 'kind' }),
      search,
      h('label', { class: 'hint', style: 'margin:0' }, onlyApp, ' applicable only'),
      countEl, selCount,
      h('span', { style: 'flex:1' }),
      h('button', { class: 'btn btn-sm', onclick: () => { const items = filterStudies(catalogue.studies, { ...f, applicability: applicability && applicability.studies }); ts.selectedStudies = items.map((x) => x.id); render(); } }, 'Select filtered'),
      h('button', { class: 'btn btn-sm', onclick: () => { ts.selectedStudies = []; render(); } }, 'Clear'),
      h('button', { class: 'btn btn-sm', disabled: !sel.size, onclick: () => runStudies(Array.from(sel), null) }, 'Run selected'),
      h('button', { class: 'btn btn-sm', disabled: f.category === 'all', onclick: () => runStudies(null, f.category) }, 'Run category'),
      h('button', { class: 'btn btn-primary btn-sm', onclick: () => runStudies(null, null) }, `Run all ${catalogue.count}`),
    );
    renderList();
    renderDetail();
    void list;
    return h('div', null,
      h('div', { class: 'hint', style: 'margin:0 0 6px 0' }, `${catalogue.count} studies (${catalogue.hand_written} hand-written, ${catalogue.templated} from templates) in ${catalogue.categories.length} categories. Unsupported studies are skipped with a reason. No AI involved.`),
      toolbar, splitView('studies', 0.55, listHost, detailHost));
  };

  // ------------------------------------------------------------------ findings view
  /** @param {any} f */
  const findingCard = (f) => {
    const ex = (f.examples || []).map((/** @type {any} */ e) => (isDeepLink(e.link) ? h('a', { href: e.link, title: e.link }, e.label) : h('span', null, e.label)));
    const metrics = Object.entries(f.metrics || {}).filter(([, v]) => v === null || typeof v !== 'object').slice(0, 8);
    return h('div', { class: `ins-finding sev-${f.severity}` },
      h('div', { class: 'ins-meta' }, sevBadge(f.severity), badge(f.level, f.level === 'hypothesis' ? 'hyp' : 'neutral', 'evidence level'), h('span', { class: 'mono' }, f.study_id), f.category ? h('span', null, f.category) : null),
      h('h4', null, f.title),
      metrics.length ? h('div', { class: 'ins-meta' }, ...metrics.map(([k, v]) => h('span', null, `${k}=${typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(3)) : v}`))) : null,
      ex.length ? h('div', { class: 'ins-ex' }, ...ex) : null,
      h('div', { class: 'ins-meta', style: 'margin-top:4px' },
        h('details', null, h('summary', null, 'evidence JSON'), h('pre', { class: 'ins-json' }, pretty({ metrics: f.metrics, evidence: f.evidence }))),
        h('button', { class: 'btn btn-sm', onclick: () => askAbout(f) }, 'Ask AI'),
        h('button', { class: 'btn btn-sm', onclick: () => { detailStudy = f.study_id; ts.detailStudy = f.study_id; ts.view = 'studies'; renderBar(); render(); } }, 'Study'),
      ));
  };

  const findingsView = () => {
    const doc = ts.doc;
    if (!doc) return empty('No study results yet', 'Run studies from the Studies view (Run all takes a few seconds per run).');
    const f = ts.findFilter;
    const sevSet = new Set(f.severities);
    const list = filterFindings(doc.ranked_findings, { ...f, severities: sevSet });
    const counts = severityCounts(doc.ranked_findings);
    const search = /** @type {HTMLInputElement} */ (h('input', { class: 'num ins-search', type: 'search', placeholder: 'filter findings', value: f.text }));
    search.addEventListener('change', () => { f.text = search.value; render(); });
    const cats = [{ value: 'all', label: 'All categories' }, ...((catalogue && catalogue.categories) || []).map((/** @type {any} */ c) => ({ value: c.id, label: c.title }))];
    const errs = (doc.results || []).filter((/** @type {any} */ r) => r.status === 'error');
    const skipped = (doc.results || []).filter((/** @type {any} */ r) => r.status === 'skipped');
    const host = h('div');
    for (const x of list.slice(0, 300)) host.append(findingCard(x));
    if (list.length > 300) host.append(h('div', { class: 'hint' }, `${list.length - 300} more findings; narrow the filter or export JSON.`));
    return h('div', null,
      h('div', { class: 'ins-bar', style: 'border:0; padding:0 0 8px 0' },
        chips(SEVERITIES.map((s) => ({ value: s, label: `${s} (${counts[s] || 0})` })), sevSet, (next) => { f.severities = Array.from(next); render(); }, 'severity'),
        selectEl(cats, f.category, (v) => { f.category = v; render(); }, { 'aria-label': 'category' }),
        selectEl([{ value: 'all', label: 'All levels' }, { value: 'observation', label: 'observation' }, { value: 'correlation', label: 'correlation' }, { value: 'hypothesis', label: 'hypothesis' }], f.level, (v) => { f.level = v; render(); }, { 'aria-label': 'level' }),
        search,
        h('span', { style: 'flex:1' }),
        h('span', { class: 'hint', style: 'margin:0' }, `${doc.summary.studies} studies · ${doc.summary.status.ok} ok · ${doc.summary.status.skipped} skipped · ${doc.summary.status.error} errors · key ${doc.content_key}`),
        h('button', { class: 'btn btn-sm', onclick: async () => {
          try { const d = await api.exportDoc(doc.run, doc.run_b, thresholds()); downloadBlob(`studies_${doc.run}${doc.run_b ? '_vs_' + doc.run_b : ''}.json`, JSON.stringify(d, null, 1), 'application/json'); } catch (e) { toast(String(/** @type {any} */ (e).message || e), 'error'); }
        } }, 'Export JSON'),
      ),
      h('div', { class: 'hint', style: 'margin:0 0 6px 0' }, `${list.length} findings shown. Ranked by severity, then magnitude, then evidence level. Findings are rule-based observations / correlations / hypotheses, not causes. Example links open the frame, detection, query or track in the other tabs.`),
      errs.length ? h('div', { class: 'warn-box' }, `${errs.length} studies failed: ${errs.slice(0, 5).map((/** @type {any} */ r) => `${r.study_id} (${r.reason})`).join('; ')}`) : null,
      host,
      skipped.length ? h('details', null, h('summary', null, `${skipped.length} skipped studies`), h('pre', { class: 'ins-json' }, skipped.map((/** @type {any} */ r) => `${r.study_id}: ${r.reason}`).join('\n'))) : null,
    );
  };

  // ------------------------------------------------------------------ label review view
  let labelsBusy = false;
  /** @type {any} */ let labelTable = null;

  const loadLabels = async () => {
    const s = ctx.store.getState();
    if (!s.run || labelsBusy) return;
    labelsBusy = true;
    const run = s.run;
    try {
      ts.labels = { run, doc: await api.labels(run), error: null };
    } catch (e) {
      ts.labels = { run, doc: null, error: e };
    }
    labelsBusy = false;
    if (alive && ts.view === 'labels') { renderBar(); render(); }   // a run change meanwhile: render() starts the reload
  };

  /** @param {any} r */
  const reasonBadges = (r) => h('span', { class: 'ins-meta' }, ...r.reasons.map((/** @type {any} */ x) =>
    badge(x.code, x.weight >= 3 ? 'fp' : x.weight === 2 ? 'warn' : 'neutral', x.detail)));

  const labelsView = () => {
    const s = ctx.store.getState();
    if (!s.run) return empty('No run selected', 'Choose a run in the top bar.');
    const lab = ts.labels;
    if (!lab || lab.run !== s.run) {
      loadLabels();
      return loading(`Checking the labels of ${s.run} (every label check on every GT box; a few seconds on a large run)...`);
    }
    if (lab.error) return errorBox(lab.error, () => { ts.labels = null; renderBar(); render(); });
    const doc = lab.doc;
    const f = ts.labelFilter;
    /** @type {any[]} */ let rows = [];
    const minIn = /** @type {HTMLInputElement} */ (h('input', { class: 'num', type: 'number', min: '1', step: '1', value: String(f.minScore), style: 'width:64px', 'aria-label': 'minimum score' }));
    const countEl = h('span', { class: 'hint', style: 'margin:0' });
    const chipsHost = h('span');
    const csvBtn = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn btn-sm', onclick: () => downloadBlob(`label_review_${doc.run}.csv`, labelsCsv(rows), 'text/csv') }, 'Download CSV'));
    const detailHost = h('div');
    /** @type {any} */ let selected = null;
    const showDetail = (/** @type {any} */ r) => {
      selected = r;
      clear(detailHost);
      if (!r) { detailHost.append(h('div', { class: 'hint' }, 'Select a row to see why it was flagged. Enter or double-click opens the box in the workbench.')); return; }
      detailHost.append(card(`${r.seq}#${r.index} GT ${r.gt_id} \u00b7 ${r.cls_name} \u00b7 ${r.range_m} m \u00b7 score ${r.score}`, h('div', null,
        ...r.reasons.map((/** @type {any} */ x) => h('div', { class: 'ins-meta', style: 'margin-bottom:4px' }, badge(x.code, x.weight >= 3 ? 'fp' : x.weight === 2 ? 'warn' : 'neutral', `weight ${x.weight}`), h('span', null, x.detail))),
        isDeepLink(r.link) ? h('a', { class: 'btn btn-sm', href: r.link }, 'Open in the workbench') : null), { kind: 'observation' }));
    };
    const tableHost = h('div', { class: 'table-host', style: 'height: calc(100vh - 430px); min-height: 220px' });
    // chips / min score only change the rows: the table (search text, sort, selection) stays
    const apply = (/** @type {string | null} */ focusChip = null) => {
      const sel = new Set(f.reasons.filter((/** @type {string} */ c) => c in doc.by_reason));
      rows = filterLabelRows(doc.rows, { reasons: sel, minScore: f.minScore });
      const opts = reasonChips(doc.by_reason);
      clear(chipsHost);
      chipsHost.append(chips(opts, sel, (next) => {
        const changed = opts.find((o) => next.has(o.value) !== sel.has(o.value));
        f.reasons = Array.from(next);
        apply(changed ? changed.value : null);
      }, 'reason'));
      if (focusChip) {   // the chips were rebuilt: keep the keyboard focus on the one that was used
        const at = opts.findIndex((o) => o.value === focusChip);
        const btn = /** @type {HTMLElement | undefined} */ (chipsHost.querySelectorAll('button')[at]);
        if (btn) btn.focus();
      }
      countEl.textContent = `${rows.length} of ${doc.rows.length} rows`;
      csvBtn.disabled = !rows.length;
      if (labelTable) labelTable.setRows(rows);
      if (selected && !rows.includes(selected)) {   // the selected row was filtered out: its card must not stay
        showDetail(null);
        if (labelTable) labelTable.setSelected(null, { scroll: false });
      }
    };
    minIn.addEventListener('change', () => { f.minScore = Math.max(1, Number(minIn.value) || 1); minIn.value = String(f.minScore); apply(); });
    const unavailable = Object.entries(doc.unavailable || {});
    const view = h('div', null,
      h('div', { class: 'hint', style: 'margin:0 0 6px 0' }, `${labelSummary(doc)}. A box is flagged by one or more rule-based checks and scored by their weights; flagged boxes are candidates to review, not proven label errors.`),
      unavailable.length ? h('div', { class: 'hint', style: 'margin:0 0 6px 0' }, `Not checked: ${unavailable.map(([c, why]) => `${c} (${why})`).join('; ')}`) : null,
      h('div', { class: 'ins-bar', style: 'border:0; padding:0 0 8px 0' },
        chipsHost,
        h('label', { class: 'hint', style: 'margin:0' }, 'min score ', minIn),
        countEl,
        h('span', { style: 'flex:1' }),
        h('button', { class: 'btn btn-sm', onclick: () => { ts.labels = null; renderBar(); render(); }, title: 'Recompute from the run files' }, 'Reload'),
        csvBtn),
      tableHost, detailHost);
    if (labelTable) labelTable.destroy();
    labelTable = new DataTable(tableHost, {
      ariaLabel: 'Suspicious labels',
      getId: (/** @type {any} */ r) => `${r.seq}#${r.index}#${r.gt_id}`,
      searchPlaceholder: 'Filter rows (class, sequence, reason...)',
      columns: [
        { key: 'score', label: 'Score', width: 60, align: 'right', title: 'Sum of the reason weights' },
        { key: 'seq', label: 'Seq', width: 90 },
        { key: 'index', label: 'Frame', width: 64, align: 'right' },
        { key: 'gt_id', label: 'GT', width: 56, align: 'right' },
        { key: 'track_id', label: 'Track', width: 64, align: 'right' },
        { key: 'cls_name', label: 'Class', width: 90 },
        { key: 'range_m', label: 'Range m', width: 74, align: 'right' },
        { key: 'reasons', label: 'Reasons', width: 'minmax(260px, 3fr)', sortable: false, value: (/** @type {any} */ r) => r.reasons.map((/** @type {any} */ x) => `${x.code} ${x.detail}`).join(' '), render: reasonBadges },
      ],
      onSelect: showDetail,
      onActivate: (/** @type {any} */ r) => { if (isDeepLink(r.link)) location.hash = r.link; },
    });
    apply();
    showDetail(null);
    return view;
  };

  // ------------------------------------------------------------------ prompts view
  const currentValues = async () => {
    const s = ctx.store.getState();
    let frame = null;
    let classes = [];
    if (s.run && s.seq) {
      try { frame = await ctx.data.frame(s.run, s.seq, s.frame); } catch { frame = null; }
      try { classes = (await ctx.data.manifest(s.run)).model.classes || []; } catch { classes = []; }
    }
    return placeholderValues(s, { frame, profile, classes, finding: ts.lastFinding || null });
  };

  const promptsView = () => {
    if (!prompts) return loading('Loading the prompt library…');
    const f = ts.promptFilter;
    const cats = [{ value: 'all', label: 'All categories' }, ...prompts.categories.map((/** @type {any} */ c) => ({ value: c.category, label: `${c.title} (${c.prompts.length})` }))];
    const listHost = h('div', { class: 'ins-list' });
    const detailHost = h('div');
    const search = /** @type {HTMLInputElement} */ (h('input', { class: 'num ins-search', type: 'search', placeholder: 'search prompts (text, F-/FM-/OPP- ids)', value: f.text }));
    const renderList = () => {
      clear(listHost);
      const items = filterPrompts(prompts, f);
      for (const p of items) {
        listHost.append(h('div', { class: `ins-row ${selPrompt && selPrompt.id === p.id ? 'on' : ''}`, style: 'grid-template-columns: 1fr auto', onclick: () => { selPrompt = p; renderList(); renderDetail(); } },
          h('div', null, h('div', null, p.title), h('div', { class: 'ins-id' }, `${p.id} · needs ${p.context.join(', ')}`)), h('span', { class: 'ins-id' }, (p.refs || []).join(' '))));
      }
      if (!items.length) listHost.append(empty('No prompt matches'));
    };
    search.addEventListener('input', () => { f.text = search.value; renderList(); });
    const renderDetail = async () => {
      clear(detailHost);
      if (!selPrompt) { detailHost.append(empty('Select a prompt', `${prompts.count} prompts in ${prompts.categories.length} categories. Placeholders are filled from the current run and selection.`)); return; }
      const p = selPrompt;
      const vals = await currentValues();
      /** @type {Record<string, HTMLInputElement>} */
      const inputs = {};
      const phs = p.placeholders && p.placeholders.length ? p.placeholders : extractPlaceholders(p.template);
      const preview = h('pre', { class: 'ins-json', style: 'white-space:pre-wrap' });
      const update = () => {
        const v = { ...vals };
        for (const k of phs) v[k] = inputs[k].value;
        const r = fillTemplate(p.template, v);
        preview.textContent = r.text + (r.missing.length ? `\n\n[missing: ${r.missing.join(', ')}]` : '');
        return r;
      };
      const grid = h('div', { class: 'ins-ph' });
      for (const k of phs) {
        const def = (prompts.placeholders || {})[k];
        const inp = /** @type {HTMLInputElement} */ (h('input', { class: 'num', value: vals[k] ?? '', placeholder: def ? def.description : k }));
        inp.addEventListener('input', update);
        inputs[k] = inp;
        grid.append(h('label', { class: 'mono', title: def ? `${def.description} (from ${def.source})` : '' }, k), inp);
      }
      update();
      detailHost.append(card(p.title, h('div', null,
        h('div', { class: 'hint' }, h('b', null, 'Why ask this: '), p.why),
        kv([['id', h('span', { class: 'mono' }, p.id)], ['context', p.context.join(', ')], ['docs', p.docs.join(', ')], ['refs', (p.refs || []).join(', ') || '—']]),
        phs.length ? grid : h('div', { class: 'hint' }, 'No placeholders.'),
        preview,
        h('div', { style: 'display:flex; gap:6px; margin-top:6px' },
          h('button', { class: 'btn btn-primary btn-sm', onclick: () => { const r = update(); ts.chat.question = r.text; ts.chat.promptId = p.id; ts.chat.context = ''; ts.chat.contextInfo = null; ts.view = 'chat'; renderBar(); render(); } }, 'Use in chat'),
          h('button', { class: 'btn btn-sm', onclick: async () => { const r = update(); try { await navigator.clipboard.writeText(r.text); toast('Prompt copied'); } catch { toast('Clipboard not available', 'warn'); } } }, 'Copy'),
        ),
      )));
    };
    renderList();
    renderDetail();
    return h('div', null,
      h('div', { class: 'ins-bar', style: 'border:0; padding:0 0 8px 0' },
        selectEl(cats, f.category, (v) => { f.category = v; renderList(); }, { 'aria-label': 'prompt category' }), search,
        h('span', { class: 'hint', style: 'margin:0' }, 'Templates reference workspace docs; the chat context adds matching doc excerpts.')),
      splitView('prompts', 0.5, listHost, detailHost));
  };

  // ------------------------------------------------------------------ chat view
  /** @param {any} f */
  const askAbout = (f) => {
    ts.lastFinding = f;
    ts.chat.question = `Explain the finding '${f.title}' of study ${f.study_id} for run ${ctx.store.getState().run}. Which mechanisms could produce it (with FM-/F- ids) and which single experiment would discriminate between them?`;
    ts.chat.promptId = 'understanding_run.finding_explain';
    ts.chat.studyIds = [f.study_id];
    ts.chat.context = '';
    ts.chat.contextInfo = null;
    ts.view = 'chat';
    renderBar();
    render();
  };

  const chatRequest = () => {
    const s = ctx.store.getState();
    return {
      run: s.run, run_b: s.runB && s.runB !== s.run ? s.runB : null, question: ts.chat.question,
      selection: selectionFromState(s), study_ids: ts.chat.studyIds || null, ...thresholds(),
      include: ['run', 'summary', 'findings', 'selection', 'compare'].concat(ts.chat.includeDocs ? ['docs'] : []),
    };
  };

  const chatView = () => {
    const c = ts.chat;
    const q = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'ins-text', rows: '5', placeholder: 'Ask about this run, the selection or a finding…' }));
    q.value = c.question || '';
    q.addEventListener('input', () => { c.question = q.value; });
    const ctxArea = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'ins-text', rows: '14', placeholder: 'Build the context first; you can edit it before sending.' }));
    ctxArea.value = c.context || '';
    ctxArea.addEventListener('input', () => { c.context = ctxArea.value; info.textContent = `${ctxArea.value.length} chars (edited)`; });
    const info = h('span', { class: 'hint', style: 'margin:0' }, c.contextInfo ? `${c.contextInfo.chars} / ${c.contextInfo.max_context_chars} chars · parts: ${c.contextInfo.parts.map((/** @type {any} */ p) => `${p.name} ${p.chars}${p.truncated ? ' (cut)' : ''}`).join(', ')}` : 'no context built');
    const status = h('div');
    const docsCb = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: c.includeDocs }));
    docsCb.addEventListener('change', () => { c.includeDocs = docsCb.checked; });
    const build = async () => {
      status.textContent = 'Building context…';
      try {
        const r = await api.context(chatRequest());
        c.context = r.context;
        c.contextInfo = r;
        ctxArea.value = r.context;
        info.textContent = `${r.chars} / ${r.max_context_chars} chars · parts: ${r.parts.map((/** @type {any} */ p) => `${p.name} ${p.chars}${p.truncated ? ' (cut)' : ''}`).join(', ')}`;
        status.textContent = '';
      } catch (e) { clear(status); status.append(errorBox(e)); }
    };
    const send = async () => {
      if (!c.question.trim()) { toast('Write a question first', 'warn'); return; }
      if (!c.context) await build();
      clear(status);
      status.append(loading('Waiting for the local model…'));
      try {
        const r = await api.chat({ ...chatRequest(), context: c.context, messages: c.history.flatMap((/** @type {any} */ m) => [{ role: 'user', content: m.q }, { role: 'assistant', content: m.a }]).slice(-8) });
        c.history.push({ q: r.question, a: r.answer, context: r.context_used, model: r.model, ms: r.ms, usage: r.usage });
        clear(status);
        render();
      } catch (e) {
        clear(status);
        const err = /** @type {any} */ (e);
        status.append(errorBox(err), h('div', { class: 'hint' }, err && err.status === 503 ? 'The local AI endpoint is down or unreachable. The context above was not sent anywhere else; start the server configured in config/ai.toml and retry.' : ''));
        checkHealth();
      }
    };
    const hist = h('div');
    for (const m of c.history.slice().reverse()) {
      hist.append(h('div', { class: 'ins-msg user' }, h('b', null, 'You: '), m.q));
      hist.append(h('div', { class: 'ins-msg' },
        h('div', { class: 'ins-meta' }, `model ${m.model || '—'} · ${m.ms} ms${m.usage && m.usage.total_tokens ? ` · ${m.usage.total_tokens} tokens` : ''}`),
        h('div', { class: 'ins-answer' }, m.a),
        h('details', null, h('summary', null, `context used (${(m.context || '').length} chars)`), h('pre', { class: 'ins-json' }, m.context || ''))));
    }
    return splitView('chat', 0.5,
      h('div', null,
        card('Question', h('div', null, q,
          h('div', { class: 'ins-bar', style: 'border:0; padding:6px 0 0 0' },
            h('button', { class: 'btn btn-sm', onclick: build }, 'Build context'),
            h('button', { class: 'btn btn-primary btn-sm', onclick: send, disabled: mock }, 'Send to local AI'),
            h('label', { class: 'hint', style: 'margin:0' }, docsCb, ' doc excerpts'),
            h('button', { class: 'btn btn-sm', onclick: () => { c.history = []; render(); } }, 'Clear history'),
            c.promptId ? h('span', { class: 'hint', style: 'margin:0' }, `prompt ${c.promptId}`) : null),
          status), { subtitle: health && health.base_url ? `→ ${health.base_url}` : '' }),
        card('Context (editable, sent verbatim)', h('div', null, info, ctxArea,
          h('div', { class: 'hint' }, 'Built from: run manifest/profile, run summary, ranked study findings, the current selection evidence JSON and doc excerpts found by keyword search over docs/. The system prompt asks for grounded answers that separate observation, correlation and hypothesis.')))),
      h('div', null, c.history.length ? hist : empty('No answers yet', 'Answers appear here with the exact context that was sent.')));
  };

  // ------------------------------------------------------------------ render
  const render = () => {
    if (!alive) return;
    clear(body);
    if (labelTable) { labelTable.destroy(); labelTable = null; }
    if (mock) {
      body.append(empty('Insights needs the workbench backend', 'The page runs on the mock data service. Start backend/run_backend.py and open the workbench from it.'));
      return;
    }
    if (!ctx.store.getState().run && ts.view !== 'prompts') body.append(h('div', { class: 'hint' }, 'No run selected: choose a run in the top bar to run studies or build a context.'));
    const v = ts.view;
    body.append(v === 'studies' ? studiesView() : v === 'findings' ? findingsView() : v === 'labels' ? labelsView() : v === 'prompts' ? promptsView() : chatView());
  };

  const unsub = ctx.store.subscribe(() => { applicability = null; ts.doc = null; ts.labels = null; renderBar(); loadBase(); if (ts.view === 'labels') render(); }, (s) => `${s.run}|${s.runB}|${s.filters.scoreThr}|${s.filters.distThr}`);
  renderBar();
  render();
  if (!mock) {
    loadBase();
    checkHealth();
  }
  return {
    unmount() {
      alive = false;
      if (labelTable) labelTable.destroy();
      unsub();
    },
  };
}
