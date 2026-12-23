// @ts-check
/**
 * Query & Cohorts (extension tab 'cohorts'): query-first evaluation over a materialised evidence store
 * (backend/gtdebug_backend/evidence, routes /api/x/evidence/...).
 *  - SQL: read-only SQL editor with schema browser and example queries; result table with deep links.
 *  - Cohort metrics: cohort (WHERE over object_state, or a saved cohort) x models x match config -> recall,
 *    precision, errors, tracking continuity with Wilson CIs; two models on the identical population.
 *  - FP forensics: categories, hypotheses, concentrations by context, representative cases with deep links.
 *  - Saved cohorts: logical datasets (predicate + dataset version).
 * With the sensor state plug-in there is a second data source: metrics for any selection of the sensor state store (metrics_view.js).
 * Docs: features/query_and_cohorts.md, schemas/evidence_v1.md.
 */
import { nextEmpty } from '../_shared.js';
import { h, clear, downloadBlob } from '../../core/util.js';
import { segmented, toast, empty } from '../../components/ui.js';
import { EvidenceApi } from './cohorts_api.js';
import { cohortId, cohortSql, groupExamples, insertAt, toCsv, whereFromSql } from './cohorts_logic.js';
import { ensureStyle, errorText, forensicsView, metricsView, resultTable, schemaBrowser } from './cohorts_views.js';
import { createSplit } from '../../components/SplitPane.js';
import { SensorStateApi } from './sensor_state_api.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const VIEWS = [
  { value: 'sql', label: 'SQL', title: 'Read-only SQL over the evidence tables' },
  { value: 'metrics', label: 'Cohort metrics', title: 'Cohort x models x match config' },
  { value: 'forensics', label: 'FP forensics', title: 'Categories, concentrations, representative cases' },
  { value: 'saved', label: 'Saved cohorts', title: 'Logical datasets: predicate + dataset version' },
];
const DEFAULT_SQL = "SELECT seq_id, frame_index, gt_id, class, distance_m, azimuth_deg, cams_visible\nFROM object_state\nWHERE ignore = 0 AND distance_m > 30\nORDER BY distance_m DESC";
const FP_MODES = [
  { value: 'auto', label: 'auto (cohort predicate on predictions)' },
  { value: 'predicate', label: 'predicate (FP where below)' },
  { value: 'near_cohort', label: 'near cohort objects' },
  { value: 'all', label: 'all FPs of the covered frames' },
];

const SOURCE_KEY = 'gtwb.cohorts.source';

/**
 * The tab: the evidence store as before, or the sensor state store. The choice is remembered in this browser; without the sensor state plug-in
 * there is no choice and the tab is the evidence view alone.
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  ensureStyle();
  const st = ctx.tabState('cohorts');
  try { st.source = st.source || localStorage.getItem(SOURCE_KEY) || ''; } catch { st.source = st.source || ''; }
  const life = new AbortController();
  const head = h('div', { class: 'coh-source', hidden: true }), body = h('div', { class: 'mx-page' });
  const page = h('div', { class: 'tab tab-scroll' }, head, body);
  root.append(page);
  /** @type {{unmount(): void} | null} */ let view = null;
  let turn = 0;
  const show = async () => {
    const my = ++turn;
    if (view) view.unmount();
    view = null;
    clear(body);
    if (st.source !== 'sensor_state') { view = mountEvidence(body, ctx); return; }
    const { createMetricsView } = await import('./metrics_view.js');
    if (my === turn && !life.signal.aborted) view = createMetricsView(body, ctx);
  };
  const choose = (/** @type {string} */ v) => {
    if (v === st.source) return;
    st.source = v;
    try { localStorage.setItem(SOURCE_KEY, v); } catch { /* a browser without storage: the choice lasts until reload */ }
    drawHead();
    show();
  };
  const drawHead = () => {
    clear(head).append('Data source', segmented([{ value: 'evidence', label: 'Evidence store', title: 'Materialised runs: SQL, cohorts, FP forensics' },
      { value: 'sensor_state', label: 'Sensor state', title: 'Stored facts of every object: metrics for any selection' }], st.source, choose, 'Data source'));
    head.hidden = false;
  };
  if (ctx.client && ctx.client.mode !== 'mock') {
    const api = new SensorStateApi(ctx.client.base || '');
    api.status(life.signal).then(drawHead, (/** @type {any} */ err) => {
      if (life.signal.aborted || err.status !== 404 || st.source !== 'sensor_state') return;       // the plug-in is switched off: the tab as it was before
      st.source = 'evidence';
      show();
    });
    // nothing chosen yet in this browser: a store with a matched model opens on its results, else the evidence store (not remembered)
    if (!st.source) {
      body.append(h('div', { class: 'coh-meta' }, 'Looking at the store …'));
      defaultSource(api, life.signal).then((source) => { if (life.signal.aborted) return; st.source = st.source || source; if (!head.hidden) drawHead(); show(); });
      return { unmount() { turn++; life.abort(); if (view) view.unmount(); } };
    }
  } else st.source = 'evidence';
  show();
  return { unmount() { turn++; life.abort(); if (view) view.unmount(); } };
}

/** The source a browser starts with: the sensor state when the store has a matched model. A store that does not answer counts as none. @param {SensorStateApi} api @param {AbortSignal} signal */
export async function defaultSource(api, signal) {
  const limit = new AbortController();
  const stop = () => limit.abort();
  signal.addEventListener('abort', stop);
  const timer = setTimeout(stop, 15000);
  try {
    const got = await api.get('metrics', undefined, limit.signal);
    return got && Array.isArray(got.match_sets) && got.match_sets.length ? 'sensor_state' : 'evidence';
  } catch {
    return 'evidence';
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', stop);
  }
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
function mountEvidence(root, ctx) {
  ensureStyle();
  const api = new EvidenceApi(ctx.client);
  const st = ctx.tabState('cohorts');
  Object.assign(st, { view: 'sql', sql: DEFAULT_SQL, where: "class = 'car' AND distance_m > 30", fpWhere: '', fpMode: 'auto', ...st });
  /** @type {{datasets: any[], schema: any, models: any[], configs: any[], examples: any[], cohorts: any[]}} */
  const data = { datasets: [], schema: null, models: [], configs: [], examples: [], cohorts: [] };
  /** @type {AbortController | null} */
  let ctl = null;
  let alive = true;

  const head = h('div', { class: 'coh-bar' });
  const body = h('div', { class: 'coh' });
  root.append(h('div', { class: 'coh' }, head, body));

  const signal = () => {
    if (ctl) ctl.abort();
    ctl = new AbortController();
    return ctl.signal;
  };
  const cfgInfo = () => data.configs.find((c) => c.match_config_id === st.cfg) || data.configs[0] || null;
  const linkDefaults = () => {
    const c = cfgInfo();
    return { model: st.models?.[0] || data.models[0]?.model_id || null, scoreThr: c ? c.score_thr : null, distThr: c ? c.dist_thr_m : null };
  };

  async function loadDatasets() {
    clear(body);
    body.append(h('div', { class: 'coh-meta' }, 'Loading evidence datasets…'));
    try {
      const [ds, ex] = await Promise.all([api.datasets(), api.examples().catch(() => ({ examples: [] }))]);
      if (!alive) return;
      data.datasets = Array.isArray(ds) ? ds.filter((d) => !d.error) : [];
      data.examples = ex.examples || [];
      if (!data.datasets.find((d) => d.dataset_version === st.dv)) st.dv = data.datasets[0]?.dataset_version || null;
      if (st.dv) await loadDataset();
      else render();
    } catch (e) {
      if (!alive) return;
      clear(body);
      body.append(empty('Evidence extension not available', 'Start the backend (backend/run_backend.py); the tab needs /api/x/evidence. ' + String(/** @type {any} */ (e).message || e)));
    }
  }

  async function loadDataset() {
    const dv = /** @type {string} */ (st.dv);
    const [schema, models, configs, cohorts] = await Promise.all([api.schema(dv), api.models(dv), api.matchConfigs(dv), api.cohorts(dv)]);
    if (!alive) return;
    Object.assign(data, { schema, models, configs, cohorts });
    const ids = models.map((/** @type {any} */ m) => m.model_id);
    const s = ctx.store.getState();
    if (!Array.isArray(st.models) || !st.models.every((/** @type {string} */ m) => !m || ids.includes(m))) {
      const a = ids.includes(s.run) ? s.run : ids[0];
      const b = s.runB && ids.includes(s.runB) && s.runB !== a ? s.runB : ids.find((/** @type {string} */ x) => x !== a) || '';
      st.models = [a, b];
    }
    if (!configs.find((/** @type {any} */ c) => c.match_config_id === st.cfg)) {
      st.cfg = (configs.find((/** @type {any} */ c) => c.match_config_id === 'greedy_center_bev-d2-s0.3-ca') || configs[0] || {}).match_config_id;
    }
    if (!ids.includes(st.fxModel)) st.fxModel = st.models[1] || st.models[0];
    render();
  }

  function render() {
    clear(head);
    head.append(
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Dataset version'),
        h('select', { class: 'select', onchange: async (/** @type {Event} */ e) => { st.dv = /** @type {HTMLSelectElement} */ (e.target).value; await loadDataset(); } },
          data.datasets.map((d) => h('option', { value: d.dataset_version, selected: d.dataset_version === st.dv ? true : null },
            `${d.dataset_version} (${(d.models || []).length} models, ${d.num_frames ?? '?'} frames)`)))),
      segmented(VIEWS, st.view, (v) => { st.view = v; render(); }, 'Weak spots & queries view'),
      h('span', { class: 'spacer' }),
      materializeForm());
    clear(body);
    if (!st.dv) {
      body.append(nextEmpty(ctx, 'evidence'));
      return;
    }
    if (st.view === 'sql') body.append(sqlView());
    else if (st.view === 'metrics') body.append(metricsPanel());
    else if (st.view === 'forensics') body.append(forensicsPanel());
    else body.append(savedPanel());
  }

  // ---------------------------------------------------------------- materialise
  function materializeForm() {
    const s = ctx.store.getState();
    const runs = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', style: 'width:220px', value: [s.run, s.runB].filter(Boolean).join(' '), title: 'run ids (space separated) known to this backend' }));
    const dv = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', style: 'width:120px', value: st.dv || 'dataset_v1', title: 'dataset version id' }));
    const go = async (/** @type {boolean} */ dry) => {
      try {
        const rep = await api.materialize({ runs: runs.value.split(/[\s,]+/).filter(Boolean), dataset_version: dv.value.trim(), dry_run: dry });
        const n = (rep.stages || []).filter((/** @type {any} */ x) => x.status !== 'cached').length;
        toast(`${rep.dataset_version}: ${dry ? `${n} stage(s) would be computed` : `${rep.computed_stages} stage(s) computed, ${rep.stages.length - rep.computed_stages} cached`}`);
        if (!dry) { st.dv = rep.dataset_version; await loadDatasets(); }
      } catch (e) {
        toast(String(/** @type {any} */ (e).message || e), 'error');
      }
    };
    return h('span', { class: 'coh-bar', title: 'Register / update a dataset version from runs (content-cached: unchanged stages are not recomputed)' },
      h('span', { class: 'coh-meta' }, 'Materialise'), runs, dv,
      h('button', { class: 'btn btn-sm', onclick: () => go(true) }, 'Dry run'),
      h('button', { class: 'btn btn-sm', onclick: () => go(false) }, 'Run'));
  }

  // ---------------------------------------------------------------- SQL
  function sqlView() {
    const ta = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'coh-sql', spellcheck: 'false', 'aria-label': 'SQL query' }));
    ta.value = st.sql;
    ta.addEventListener('input', () => { st.sql = ta.value; });
    const limit = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm num', type: 'number', min: '1', max: '50000', value: String(st.limit || 1000), style: 'width:80px' }));
    const out = h('div', null);
    /** @type {any} */ let last = null;
    const insert = (/** @type {string} */ text) => {
      const r = insertAt(ta.value, ta.selectionStart ?? ta.value.length, ta.selectionEnd ?? ta.value.length, text);
      ta.value = r.value;
      st.sql = r.value;
      ta.focus();
      ta.setSelectionRange(r.caret, r.caret);
    };
    const run = async () => {
      st.limit = Number(limit.value) || 1000;
      clear(out);
      out.append(h('div', { class: 'coh-meta' }, 'Running…'));
      try {
        last = await api.query(/** @type {string} */ (st.dv), ta.value, st.limit, signal());
        clear(out);
        out.append(resultTable(last, linkDefaults()));
      } catch (e) {
        if (/** @type {any} */ (e).name === 'AbortError') return;
        clear(out);
        out.append(errorText(e));
      }
    };
    ta.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); run(); }
      e.stopPropagation(); // keep workbench shortcuts out of the editor
    });
    const examples = h('div', { class: 'coh-ex' }, groupExamples(data.examples).map((g) => [
      h('div', { class: 'coh-cat' }, g.category),
      g.items.map((ex) => h('button', { title: ex.sql, onclick: () => { ta.value = ex.sql; st.sql = ex.sql; if (ex.where) st.where = ex.where; run(); } }, ex.title)),
    ]));
    const side = h('div', { class: 'coh-side' }, h('div', { class: 'coh-meta' }, 'Schema (click a column to insert)'), schemaBrowser(data.schema, insert),
      h('div', { class: 'coh-meta', style: 'margin-top:8px' }, `Examples (${data.examples.length})`), examples);
    const main = h('div', { class: 'coh' },
        ta,
        h('div', { class: 'coh-bar' },
          h('button', { class: 'btn btn-primary btn-sm', onclick: run, title: 'Ctrl+Enter' }, 'Run'),
          h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Row limit'), limit),
          h('button', { class: 'btn btn-sm', title: 'Use the WHERE of a query over object_state as the cohort predicate', onclick: () => {
            const w = whereFromSql(ta.value);
            if (!w) { toast('Write SELECT … FROM object_state WHERE <predicate> to use it as a cohort', 'warn'); return; }
            st.where = w; st.view = 'metrics'; render();
          } }, 'Use as cohort →'),
          h('button', { class: 'btn btn-sm', onclick: () => { if (last) downloadBlob(`evidence_${st.dv}_query.csv`, toCsv(last.columns, last.rows), 'text/csv'); } }, 'CSV'),
          h('span', { class: 'hint' }, 'Read-only: SELECT / WITH only; writes, ATTACH and PRAGMA writes are rejected; row limit and timeout apply.')),
        out);
    // Layouts add-on: with layouts on, the schema column and the editor sit in a split saved in the layout (ctx.layout('cohorts')); off: the old grid
    const lay = ctx.layout ? ctx.layout('cohorts') : null;
    if (lay && lay.enabled) {
      const sp = createSplit({ first: side, second: main, direction: 'row', fraction: lay.split('sql', 0.2), defaultFraction: 0.2, min: 0.1, max: 0.5,
        label: 'Schema and editor: resize', onCommit: (f) => lay.setSplit('sql', f) });
      return h('div', { class: 'coh-split' }, sp.el);
    }
    return h('div', { class: 'coh-grid' }, side, main);
  }

  // ---------------------------------------------------------------- cohort metrics
  /** @param {string} value @param {(v: string) => void} on @param {boolean} [allowNone] */
  function modelSelect(value, on, allowNone = false) {
    return h('select', { class: 'select', onchange: (/** @type {Event} */ e) => on(/** @type {HTMLSelectElement} */ (e.target).value) },
      allowNone ? h('option', { value: '', selected: !value ? true : null }, '(none)') : null,
      data.models.map((m) => h('option', { value: m.model_id, selected: m.model_id === value ? true : null }, m.model_id)));
  }
  function cfgSelect() {
    return h('select', { class: 'select', onchange: (/** @type {Event} */ e) => { st.cfg = /** @type {HTMLSelectElement} */ (e.target).value; } },
      data.configs.map((c) => h('option', { value: c.match_config_id, selected: c.match_config_id === st.cfg ? true : null }, c.match_config_id)));
  }

  function metricsPanel() {
    const where = /** @type {HTMLTextAreaElement} */ (h('textarea', { class: 'coh-sql coh-where', spellcheck: 'false', 'aria-label': 'Cohort predicate' }));
    where.value = st.where || '';
    where.addEventListener('input', () => { st.where = where.value; });
    where.addEventListener('keydown', (e) => e.stopPropagation());
    const fpw = /** @type {HTMLInputElement} */ (h('input', { class: 'input', style: 'width:100%', value: st.fpWhere || '', placeholder: 'optional FP predicate over pred_as_object, e.g. score >= 0.5 AND distance_m > 30' }));
    fpw.addEventListener('input', () => { st.fpWhere = fpw.value; });
    fpw.addEventListener('keydown', (e) => e.stopPropagation());
    const title = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', style: 'width:200px', placeholder: 'cohort title', value: st.cohortTitle || '' }));
    const out = h('div', null);
    const run = async () => {
      clear(out);
      out.append(h('div', { class: 'coh-meta' }, 'Evaluating…'));
      try {
        const models = (st.models || []).filter(Boolean);
        const res = await api.cohortEval(/** @type {string} */ (st.dv), { where: where.value, models, match_config_id: st.cfg, fp_mode: st.fpMode, fp_where: fpw.value.trim() || null }, signal());
        clear(out);
        out.append(metricsView(res));
      } catch (e) {
        if (/** @type {any} */ (e).name === 'AbortError') return;
        clear(out);
        out.append(errorText(e));
      }
    };
    const save = async () => {
      const t = title.value.trim() || where.value.slice(0, 40);
      try {
        const c = await api.saveCohort(/** @type {string} */ (st.dv), cohortId(t), { title: t, where: where.value, fp_where: fpw.value.trim() || null });
        st.cohortTitle = t;
        data.cohorts = await api.cohorts(/** @type {string} */ (st.dv));
        toast(`Saved cohort ${c.id}: ${c.population_size} GT boxes`);
      } catch (e) {
        toast(String(/** @type {any} */ (e).message || e), 'error');
      }
    };
    const saved = h('select', { class: 'select', onchange: (/** @type {Event} */ e) => {
      const c = data.cohorts.find((x) => x.id === /** @type {HTMLSelectElement} */ (e.target).value);
      if (c) { st.where = c.where; st.fpWhere = c.fp_where || ''; st.cohortTitle = c.title; render(); }
    } }, h('option', { value: '' }, 'load saved cohort…'), data.cohorts.map((c) => h('option', { value: c.id }, `${c.title} (${c.population_size ?? '?'})`)));
    return h('div', { class: 'coh' },
      h('div', { class: 'coh-meta' }, 'Cohort predicate over object_state columns (see the schema in the SQL view), e.g. ',
        h('span', { class: 'coh-pill' }, "class = 'car' AND distance_m > 30 AND lidar_points_in_gt_box > 5")),
      where,
      h('div', { class: 'coh-bar' },
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Model A (baseline)'), modelSelect(st.models?.[0] || '', (v) => { st.models = [v, st.models?.[1] || '']; })),
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Model B'), modelSelect(st.models?.[1] || '', (v) => { st.models = [st.models?.[0] || '', v]; }, true)),
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Match config'), cfgSelect()),
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'FPs'),
          h('select', { class: 'select', onchange: (/** @type {Event} */ e) => { st.fpMode = /** @type {HTMLSelectElement} */ (e.target).value; } },
            FP_MODES.map((m) => h('option', { value: m.value, selected: m.value === st.fpMode ? true : null }, m.label))))),
      fpw,
      h('div', { class: 'coh-bar' },
        h('button', { class: 'btn btn-primary btn-sm', onclick: run }, 'Evaluate cohort'),
        h('button', { class: 'btn btn-sm', onclick: () => { st.sql = cohortSql(where.value); st.view = 'sql'; render(); } }, 'Show objects in SQL'),
        h('span', { class: 'spacer' }), saved, title, h('button', { class: 'btn btn-sm', onclick: save }, 'Save cohort')),
      out);
  }

  // ---------------------------------------------------------------- forensics
  function forensicsPanel() {
    const fpw = /** @type {HTMLInputElement} */ (h('input', { class: 'input', style: 'width:100%', value: st.fxWhere || '', placeholder: "optional predicate over fp_forensics, e.g. distance_m > 50 AND class = 'car'" }));
    fpw.addEventListener('input', () => { st.fxWhere = fpw.value; });
    fpw.addEventListener('keydown', (e) => e.stopPropagation());
    const out = h('div', null);
    const run = async () => {
      clear(out);
      out.append(h('div', { class: 'coh-meta' }, 'Analysing FPs…'));
      try {
        const res = await api.forensics(/** @type {string} */ (st.dv), { model_id: st.fxModel, baseline_model_id: st.fxBaseline || null, match_config_id: st.cfg, fp_where: fpw.value.trim() || null, top_n: 6 }, signal());
        clear(out);
        out.append(forensicsView(res));
      } catch (e) {
        if (/** @type {any} */ (e).name === 'AbortError') return;
        clear(out);
        out.append(errorText(e));
      }
    };
    return h('div', { class: 'coh' },
      h('div', { class: 'coh-bar' },
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Model'), modelSelect(st.fxModel || '', (v) => { st.fxModel = v; })),
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Baseline (regressions)'), modelSelect(st.fxBaseline || '', (v) => { st.fxBaseline = v; }, true)),
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Match config'), cfgSelect()),
        h('button', { class: 'btn btn-primary btn-sm', onclick: run }, 'Analyse FPs')),
      fpw, out);
  }

  // ---------------------------------------------------------------- saved cohorts
  function savedPanel() {
    if (!data.cohorts.length) return empty('No saved cohorts', 'Save one from the Cohort metrics view. A cohort is a predicate over this immutable dataset version, not a copy.');
    return h('div', { class: 'coh-table-wrap' }, h('table', { class: 'coh-table' },
      h('thead', null, h('tr', null, ['id', 'title', 'predicate', 'GT boxes', 'population sha256', 'created', ''].map((x) => h('th', null, x)))),
      h('tbody', null, data.cohorts.map((c) => h('tr', null,
        h('td', { class: 'mono' }, c.id), h('td', null, c.title), h('td', { class: 'mono', title: c.fp_where ? `FP where: ${c.fp_where}` : '' }, c.where),
        h('td', { class: 'num' }, c.population_size ?? '—'), h('td', { class: 'mono' }, String(c.population_sha256 || '').slice(0, 12)), h('td', null, c.created || ''),
        h('td', null,
          h('button', { class: 'btn btn-sm', onclick: () => { st.where = c.where; st.fpWhere = c.fp_where || ''; st.cohortTitle = c.title; st.view = 'metrics'; render(); } }, 'Evaluate'),
          h('button', { class: 'btn btn-sm', onclick: () => { st.sql = cohortSql(c.where); st.view = 'sql'; render(); } }, 'Objects'),
          h('button', { class: 'btn btn-sm btn-danger', onclick: async () => {
            try {
              await api.deleteCohort(/** @type {string} */ (st.dv), c.id);
              data.cohorts = await api.cohorts(/** @type {string} */ (st.dv));
              render();
            } catch (e) { toast(String(/** @type {any} */ (e).message || e), 'error'); }
          } }, 'Delete')))))));
  }

  loadDatasets();
  return {
    unmount() {
      alive = false;
      if (ctl) ctl.abort();
    },
  };
}
