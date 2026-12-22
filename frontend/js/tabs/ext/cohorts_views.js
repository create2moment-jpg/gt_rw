// @ts-check
/**
 * DOM renderers of the Query & Cohorts tab: result table with deep links, schema browser, cohort metrics,
 * FP forensics dashboard. Pure shaping lives in cohorts_logic.js.
 */
import { h } from '../../core/util.js';
import { badge } from '../../components/ui.js';
import {
  categoryBars, fmtCell, fmtCI, fmtNum, hasLinkColumns, linkForRow, metricRows, rowsToObjects, topConcentrations,
} from './cohorts_logic.js';

const STYLE_ID = 'cohorts-ext-style';
const CSS = `
.coh { display:flex; flex-direction:column; gap:var(--gap); padding:var(--gap); min-height:0; }
.coh-source { display:flex; align-items:center; gap:8px; padding:8px 14px 0; font-size:var(--fs-sm); color:var(--text-dim); } .coh-source[hidden] { display:none; }
.coh-bar { display:flex; flex-wrap:wrap; gap:var(--gap); align-items:center; }
.coh-split .split-a { padding-right:6px; overflow:auto; }
.coh-split .split-b { padding-left:6px; }
.coh-grid { display:grid; grid-template-columns: 260px minmax(0,1fr); gap:var(--gap); min-height:0; }
.coh-side { max-height: 70vh; overflow:auto; border:1px solid var(--border); border-radius:var(--radius); padding:4px; background:var(--bg-1); }
.coh-side details { margin:2px 0; }
.coh-side summary { cursor:pointer; font-weight:600; font-size:var(--fs-sm); }
.coh-side .coh-col { display:flex; gap:6px; padding:1px 4px 1px 14px; cursor:pointer; font-family:var(--font-mono); font-size:var(--fs-xs); }
.coh-side .coh-col:hover { background:var(--bg-3); }
.coh-side .coh-unit { color:var(--text-faint); margin-left:auto; }
.coh-ex { display:flex; flex-direction:column; gap:1px; }
.coh-ex button { text-align:left; background:none; border:0; color:var(--text); padding:2px 6px; cursor:pointer; font-size:var(--fs-sm); border-radius:var(--radius-sm); }
.coh-ex button:hover { background:var(--bg-3); }
.coh-ex .coh-cat { color:var(--text-dim); font-size:var(--fs-xs); text-transform:uppercase; margin:6px 4px 2px; }
.coh-sql { width:100%; min-height:130px; font-family:var(--font-mono); font-size:var(--fs-md); background:var(--bg-1); color:var(--text); border:1px solid var(--border); border-radius:var(--radius); padding:6px; resize:vertical; box-sizing:border-box; }
.coh-where { width:100%; min-height:54px; }
.coh-table-wrap { overflow:auto; max-height:52vh; border:1px solid var(--border); border-radius:var(--radius); }
.coh-table { border-collapse:collapse; font-size:var(--fs-sm); width:max-content; min-width:100%; }
.coh-table th, .coh-table td { padding:2px 8px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }
.coh-table th { position:sticky; top:0; background:var(--bg-2); z-index:1; }
.coh-table td.num { text-align:right; font-family:var(--font-mono); }
.coh-table td.null { color:var(--text-faint); }
.coh-meta { color:var(--text-dim); font-size:var(--fs-sm); }
.coh-bars { display:flex; flex-direction:column; gap:3px; min-width:260px; }
.coh-barrow { display:grid; grid-template-columns: 130px 1fr 70px; gap:6px; align-items:center; font-size:var(--fs-sm); }
.coh-bartrack { background:var(--bg-3); height:10px; border-radius:2px; overflow:hidden; }
.coh-barfill { background:var(--fp); height:100%; }
.coh-up { color:var(--tp); } .coh-down { color:var(--fp); }
.coh-cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap:var(--gap); }
.coh-case { display:grid; grid-template-columns: 150px 1fr auto; gap:6px; font-size:var(--fs-sm); padding:2px 0; border-bottom:1px solid var(--border); }
.coh-err { color:var(--fp); white-space:pre-wrap; font-family:var(--font-mono); font-size:var(--fs-sm); }
.coh-pill { font-family:var(--font-mono); font-size:var(--fs-xs); background:var(--bg-3); padding:1px 5px; border-radius:var(--radius-sm); }
`;

export function ensureStyle() {
  if (typeof document === 'undefined' || document.getElementById(STYLE_ID)) return;
  document.head.appendChild(h('style', { id: STYLE_ID }, CSS));
}

/**
 * @param {{columns: string[], rows: any[][], truncated?: boolean, elapsed_ms?: number, row_count?: number}} res
 * @param {import('./cohorts_logic.js').LinkDefaults} [linkDefaults]
 * @param {number} [maxRows]
 */
export function resultTable(res, linkDefaults = {}, maxRows = 1000) {
  const linkable = hasLinkColumns(res.columns);
  const objs = linkable ? rowsToObjects(res.columns, res.rows) : [];
  const shown = res.rows.slice(0, maxRows);
  const head = h('tr', null, linkable ? h('th', null, '') : null, res.columns.map((c) => h('th', null, c)));
  const body = shown.map((r, i) => {
    const link = linkable ? linkForRow(objs[i], linkDefaults) : null;
    return h('tr', null,
      linkable ? h('td', null, link ? h('a', { href: link, title: 'Open in FP / FN Investigation' }, 'open') : '') : null,
      r.map((v) => h('td', { class: v === null ? 'null' : typeof v === 'number' ? 'num' : '' }, fmtCell(v))));
  });
  return h('div', null,
    h('div', { class: 'coh-meta' }, `${res.rows.length} row(s)${res.truncated ? ' (truncated by the row limit)' : ''}`,
      res.elapsed_ms !== undefined ? ` · ${res.elapsed_ms} ms` : '', shown.length < res.rows.length ? ` · showing ${shown.length}` : ''),
    h('div', { class: 'coh-table-wrap' }, h('table', { class: 'coh-table' }, h('thead', null, head), h('tbody', null, body))));
}

/**
 * Schema browser: tables -> columns (click inserts the name).
 * @param {any} schema GET .../schema
 * @param {(text: string) => void} onInsert
 */
export function schemaBrowser(schema, onInsert) {
  const out = h('div', null);
  for (const t of (schema && schema.tables) || []) {
    const d = h('details', { open: t.name === 'object_state' ? true : null },
      h('summary', { title: `${t.description}\nGrain: ${t.grain}` }, t.name, ' ',
        h('span', { class: 'coh-unit' }, t.kind === 'view' ? 'view' : t.rows !== null && t.rows !== undefined ? `${t.rows} rows` : '')),
      t.columns.map((/** @type {any} */ c) => h('div', {
        class: 'coh-col', title: `${c.type}${c.unit ? ` [${c.unit}]` : ''}: ${c.description || ''}`,
        onclick: () => onInsert(c.name),
      }, c.name, h('span', { class: 'coh-unit' }, c.unit || ''))));
    d.querySelector('summary')?.addEventListener('dblclick', () => onInsert(t.name));
    out.append(d);
  }
  return out;
}

/** @param {Array<{key: string, n: number, share: number}>} bars @param {string} [color] */
export function barList(bars, color) {
  return h('div', { class: 'coh-bars' }, bars.map((b) => h('div', { class: 'coh-barrow' },
    h('span', { class: 'trunc', title: b.key }, b.key),
    h('span', { class: 'coh-bartrack' }, h('span', { class: 'coh-barfill', style: `width:${(100 * b.share).toFixed(1)}%;${color ? `background:${color}` : ''}`, })),
    h('span', { class: 'mono' }, `${b.n} (${(100 * b.share).toFixed(0)}%)`))));
}

/** @param {any} res cohort-eval response */
export function metricsView(res) {
  const ms = res.models || [];
  const rows = metricRows(res);
  const pop = res.population || {};
  const head = h('tr', null, h('th', null, 'Metric'), ms.map((/** @type {any} */ m) => h('th', null, m.model_id)), ms.length > 1 ? h('th', null, 'Δ (last − first)') : null);
  const body = rows.map((r) => h('tr', null, h('td', null, r.metric), r.values.map((v) => h('td', { class: 'num' }, v)),
    ms.length > 1 ? h('td', { class: `num ${r.better === 'up' ? 'coh-up' : r.better === 'down' ? 'coh-down' : ''}` }, r.delta ?? '—') : null));
  const cmp = (res.comparisons || []).map((/** @type {any} */ c) => h('div', { class: 'coh-meta' },
    `${c.candidate} vs ${c.baseline} on ${c.paired_gt} paired GT boxes: both TP ${c.both_tp}, only baseline ${c.baseline_only_tp}, `
    + `only candidate ${c.candidate_only_tp}, both FN ${c.both_fn}; exact McNemar p = ${c.mcnemar_p ?? '—'}`));
  const classes = ms.length ? h('table', { class: 'coh-table' },
    h('thead', null, h('tr', null, h('th', null, 'Class'), ms.map((/** @type {any} */ m) => h('th', null, `${m.model_id} recall [95% CI]`)))),
    h('tbody', null, [...new Set(ms.flatMap((/** @type {any} */ m) => m.by_class.map((/** @type {any} */ c) => c.class)))].map((cls) => h('tr', null, h('td', null, String(cls)),
      ms.map((/** @type {any} */ m) => {
        const c = m.by_class.find((/** @type {any} */ x) => x.class === cls);
        return h('td', { class: 'num' }, c ? `${fmtNum(c.recall)} ${fmtCI(c.recall_ci95)} (${c.tp}/${c.tp + c.fn})` : '—');
      }))))) : null;
  return h('div', { class: 'coh' },
    h('div', { class: 'coh-meta' },
      h('b', null, `${pop.size} GT boxes`), ` in ${pop.frames} frames (${pop.tracks} tracks) · population `,
      h('span', { class: 'coh-pill', title: 'sha256 of the sorted obj_keys: identical for every compared model' }, String(pop.sha256 || '').slice(0, 12)),
      ` · match ${res.match_config?.match_config_id} · FPs: ${res.fp_mode_resolved}`, res.fp_note ? ` (${res.fp_note})` : ''),
    h('div', { class: 'coh-table-wrap' }, h('table', { class: 'coh-table' }, h('thead', null, head), h('tbody', null, body))),
    ...cmp,
    h('div', { class: 'coh-cards' },
      ...ms.map((/** @type {any} */ m) => h('div', null, h('div', { class: 'coh-meta' }, `FP categories · ${m.model_id}`), barList(categoryBars(m.fp_categories)))),
      classes ? h('div', { class: 'coh-table-wrap' }, classes) : null),
    h('div', { class: 'hint' }, 'Recall = TP / (TP + FN) over the cohort; precision = cohort TP / (cohort TP + restricted FPs); Wilson 95 % intervals. '
      + 'Values are observations on the materialised evidence; differences are not causal claims.'));
}

const CASE_LABELS = /** @type {Record<string, string>} */ ({
  highest_confidence: 'Highest confidence', longest_lived: 'Longest lived', high_sensor_evidence: 'High sensor evidence',
  high_ego_motion: 'High ego motion', ghost_track: 'Ghost track', boundary: 'Boundary (near miss)', success: 'Success (far TP)',
  model_regression: 'Model regression',
});

/** @param {any} res forensics response */
export function forensicsView(res) {
  const conc = res.concentrations || {};
  const top = topConcentrations(conc, conc.min_support || 3).slice(0, 15);
  const hyps = categoryBars(res.hypotheses || {});
  /** @type {Map<string, any[]>} */
  const byKind = new Map();
  for (const c of res.cases || []) {
    if (!byKind.has(c.kind)) byKind.set(c.kind, []);
    /** @type {any[]} */ (byKind.get(c.kind)).push(c);
  }
  const featSel = /** @type {HTMLSelectElement} */ (h('select', { class: 'select' },
    (conc.features || []).filter((/** @type {any} */ f) => f.available).map((/** @type {any} */ f) => h('option', { value: f.feature }, f.feature))));
  const featHost = h('div', null);
  const showFeat = () => {
    const f = (conc.features || []).find((/** @type {any} */ x) => x.feature === featSel.value);
    featHost.replaceChildren(f ? h('table', { class: 'coh-table' },
      h('thead', null, h('tr', null, ['bin', 'decided', 'FP', 'FP rate [95% CI]', 'FP share', 'lift'].map((x) => h('th', null, x)))),
      h('tbody', null, f.bins.map((/** @type {any} */ b) => h('tr', null, h('td', null, b.bin), h('td', { class: 'num' }, b.n), h('td', { class: 'num' }, b.fp),
        h('td', { class: 'num' }, `${fmtNum(b.fp_rate)} ${fmtCI(b.fp_rate_ci95)}`), h('td', { class: 'num' }, fmtNum(b.fp_share)),
        h('td', { class: `num ${b.lift > 1.5 ? 'coh-down' : ''}` }, fmtNum(b.lift, 2)))))) : 'no data');
  };
  featSel.addEventListener('change', showFeat);
  showFeat();
  return h('div', { class: 'coh' },
    h('div', { class: 'coh-meta' }, h('b', null, `${res.total_fp} FPs`), ` · ${res.model_id} · match ${res.match_config?.match_config_id}`,
      res.baseline_model_id ? ` · baseline ${res.baseline_model_id}` : '', ` · FP rate over decided predictions ${fmtNum(conc.fp_rate)}`),
    h('div', { class: 'coh-cards' },
      h('div', null, h('div', { class: 'coh-meta' }, 'Categories'), barList(categoryBars(res.categories))),
      h('div', null, h('div', { class: 'coh-meta' }, 'Hypotheses (an FP can have several; suggestions, not causes)'), barList(hyps, 'var(--fn)'))),
    h('div', { class: 'coh-meta' }, 'Top concentrations (lift = FP rate in bin / overall FP rate; FP ≥ min support)'),
    h('div', { class: 'coh-table-wrap' }, h('table', { class: 'coh-table' },
      h('thead', null, h('tr', null, ['feature', 'bin', 'FP / decided', 'FP rate [95% CI]', 'lift'].map((x) => h('th', null, x)))),
      h('tbody', null, top.map((b) => h('tr', null, h('td', null, b.feature), h('td', null, b.bin), h('td', { class: 'num' }, `${b.fp} / ${b.n}`),
        h('td', { class: 'num' }, `${fmtNum(b.fp_rate)} ${fmtCI(b.fp_rate_ci95)}`), h('td', { class: 'num coh-down' }, fmtNum(b.lift, 2))))))),
    h('div', { class: 'coh-bar' }, h('span', { class: 'coh-meta' }, 'Feature bins:'), featSel), featHost,
    h('div', { class: 'coh-meta' }, 'Representative cases (open = workbench frame with the detection selected)'),
    h('div', { class: 'coh-cards' }, [...byKind.entries()].map(([kind, cases]) => h('div', null,
      h('div', null, badge(CASE_LABELS[kind] || kind, kind === 'success' ? 'tp' : kind === 'model_regression' ? 'warn' : 'neutral')),
      cases.map((c) => h('div', { class: 'coh-case' },
        h('span', { class: 'mono' }, `${c.seq_id}/${c.frame_index} det ${c.det_id ?? '—'}`),
        h('span', { class: 'trunc', title: `${c.why}\n${c.hypotheses || ''}` }, `${c.category || ''} ${c.why}`),
        h('a', { href: c.link }, 'open')))))),
    res.regression ? h('div', { class: 'coh-meta' }, `Regression vs ${res.baseline_model_id}: ${res.regression.new_fp_count} new FPs, `
      + `${res.regression.regressed_gt_count} GT boxes TP for the baseline and FN for this model.`) : null,
    res.regression && res.regression.regressed_gt.length ? h('div', { class: 'coh-table-wrap' }, h('table', { class: 'coh-table' },
      h('thead', null, h('tr', null, ['GT', 'class', 'distance_m', 'baseline score', 'this model', 'baseline'].map((x) => h('th', null, x)))),
      h('tbody', null, res.regression.regressed_gt.map((/** @type {any} */ r) => h('tr', null,
        h('td', { class: 'mono' }, `${r.seq_id}/${r.frame_index} gt ${r.gt_id}`), h('td', null, r.class), h('td', { class: 'num' }, fmtNum(r.distance_m, 1)),
        h('td', { class: 'num' }, fmtNum(r.baseline_score)), h('td', null, h('a', { href: r.link }, 'open')), h('td', null, h('a', { href: r.baseline_link }, 'open'))))))) : null);
}

/** @param {any} err */
export function errorText(err) {
  return h('div', { class: 'coh-err' }, String((err && err.message) || err));
}
