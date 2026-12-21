// @ts-check
/**
 * Training & Loss tab (extension 'training', backend routes /api/x/training/...).
 * Log picker over artifacts/training/*, profile (auto / GT / 1v5r), family and layer filters, log scale.
 * Panels: alerts with hints and study-doc sections; sub-losses; log-sigmas vs equilibrium; effective
 * weights; contribution shares per family; equilibrium table; LR schedule vs epoch length (F-04);
 * gradient norm and clipping; totals; correlation heatmap; task balance and constants check.
 * Study: docs/research/loss_balancing_study.md. Pure helpers: training_logic.js.
 */
import { h, clear } from '../../core/util.js';
import { divergingColor } from '../../core/colors.js';
import { card, kv, badge, empty, asyncRegion, selectEl, segmented, simpleTable } from '../../components/ui.js';
import { createChart } from '../../components/charts.js';
import { createStepChart } from './training_chart.js';
import {
  fmtNum, fmtShare, fmtStep, subLabel, families, filterRows, sortAlerts, severityKind, seriesFor,
  familyShareSeries, eqStatus, mdBlocks, inlineSpans, colorAt, isNum,
} from './training_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

const API = '/api/x/training';
const DOC = 'docs/research/loss_balancing_study.md';
const STYLE_ID = 'tl-style';
const CSS = `
.tl-root{display:flex;flex-direction:column;height:100%;min-height:0}
.tl-bar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:6px 10px;border-bottom:1px solid var(--border);background:var(--bg-1)}
.tl-bar .lbl{color:var(--text-dim);font-size:var(--fs-xs)}
.tl-body{overflow:auto;padding:8px 10px;min-height:0;flex:1}
.tl-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:8px}
.tl-grid>.card{margin-bottom:0}
.tl-wide{grid-column:1/-1}
.tl-alert{border-left:3px solid var(--border-strong);padding:4px 8px;margin:0 0 6px;background:var(--bg-2);border-radius:var(--radius-sm)}
.tl-alert.sev-warn{border-left-color:var(--warn)}.tl-alert.sev-high{border-left-color:var(--err)}.tl-alert.sev-info{border-left-color:var(--accent)}
.tl-alert-head{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.tl-alert-title{font-weight:600}
.tl-alert p{margin:3px 0;font-size:var(--fs-sm)}
.tl-alert .obs{font-family:var(--font-mono);font-size:var(--fs-xs);color:var(--text)}
.tl-alert .why{color:var(--text-dim)}
.tl-alert .hint::before{content:'Try: ';color:var(--ok)}
.tl-doc{margin-top:4px;padding:6px 8px;border:1px dashed var(--border-strong);border-radius:var(--radius-sm);font-size:var(--fs-sm);max-height:360px;overflow:auto}
.tl-doc h1,.tl-doc h2,.tl-doc h3,.tl-doc h4,.tl-doc h5{font-size:var(--fs-md);margin:6px 0 3px}
.tl-doc pre{white-space:pre-wrap;font-size:var(--fs-xs);background:var(--bg-3);padding:4px;margin:3px 0}
.tl-doc code{font-family:var(--font-mono);font-size:var(--fs-xs);background:var(--bg-3);padding:0 2px}
.tl-doc li{margin-left:14px}
.tl-doc table{border-collapse:collapse;font-size:var(--fs-xs);margin:3px 0}.tl-doc td{border:1px solid var(--border);padding:1px 4px;vertical-align:top}
.tl-note{color:var(--text-dim);font-weight:400;font-size:var(--fs-xs)}
.tl-tip{white-space:pre;position:absolute;left:0;top:0;pointer-events:none;font-family:var(--font-mono);font-size:var(--fs-xs);z-index:5}
.tl-legend{display:flex;flex-wrap:wrap;gap:2px 8px}
.tl-legend-item{background:none;border:none;color:var(--text-dim);cursor:pointer;font-size:var(--fs-xs);padding:0;display:inline-flex;align-items:center;gap:3px}
.tl-legend-item.off{opacity:.35;text-decoration:line-through}
.tl-eq-eq{color:var(--ok)}.tl-eq-low{color:var(--fn)}.tl-eq-high{color:var(--fp)}.tl-eq-na{color:var(--text-faint)}
.tl-small{font-size:var(--fs-xs);color:var(--text-dim)}
.tl-tbl-wrap{max-height:420px;overflow:auto}
`;

function ensureStyle() {
  if (document.getElementById(STYLE_ID)) return;
  document.head.appendChild(h('style', { id: STYLE_ID }, CSS));
}

/** @param {string} s */
const enc = (s) => encodeURIComponent(s);

/**
 * Render markdown blocks safely (textContent only).
 * @param {string} md
 */
export function renderMarkdown(md) {
  const root = h('div', { class: 'tl-doc' });
  /** @param {string} text */
  const inline = (text) => inlineSpans(text).map((s) => (s.t === 'code' ? h('code', null, s.v) : s.t === 'b' ? h('b', null, s.v) : s.v));
  for (const b of mdBlocks(md)) {
    if (b.type === 'h') root.append(h(`h${Math.min(5, (b.level || 3) + 1)}`, null, ...inline(b.text || '')));
    else if (b.type === 'code') root.append(h('pre', null, b.text || ''));
    else if (b.type === 'li') root.append(h('li', null, ...inline(b.text || '')));
    else if (b.type === 'table') root.append(h('table', null, (b.rows || []).map((r) => h('tr', null, r.map((c) => h('td', null, ...inline(c)))))));
    else root.append(h('p', null, ...inline(b.text || '')));
  }
  return root;
}

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  ensureStyle();
  const st = ctx.tabState('training');
  st.profile = st.profile || 'auto';
  st.family = st.family || 'all';
  st.layer = st.layer || 'all';
  if (st.logScale === undefined) st.logScale = true;
  const bar = h('div', { class: 'tl-bar' });
  const body = h('div', { class: 'tl-body' });
  root.append(h('div', { class: 'tab tl-root' }, bar, body));
  const region = asyncRegion(body, { keepContentWhileLoading: true, loadingText: 'Analysing training log…' });
  /** @type {Array<{destroy: () => void}>} */
  let charts = [];
  /** @type {any[]} */
  let logs = [];
  /** @type {any} */
  let current = null;
  let disposed = false;

  const destroyCharts = () => { for (const c of charts) c.destroy(); charts = []; };

  const renderBar = () => {
    clear(bar);
    bar.append(
      h('span', { class: 'lbl' }, 'Log'),
      selectEl(logs.map((l) => ({ value: l.name, label: `${l.name}${l.synthetic ? ' (synthetic)' : ''}` })), st.log || '', (v) => { st.log = v; load(); },
        { 'aria-label': 'Training log', style: 'max-width:280px' }),
      h('span', { class: 'lbl' }, 'Profile'),
      segmented([{ value: 'auto', label: 'auto' }, { value: 'gt', label: 'GT', title: 'sparse_detection_temporal_ground_truth' },
        { value: '1v5r', label: '1v5r', title: 'release_temporal_1v5r (SD 42 + occupancy 12.2)' }], st.profile, (v) => { st.profile = v; renderBar(); load(); }, 'Config profile'),
    );
    if (current) {
      const fams = families(current.sublosses || []);
      bar.append(
        h('span', { class: 'lbl' }, 'Family'),
        selectEl([{ value: 'all', label: 'all' }, ...fams.map((f) => ({ value: f, label: f }))], st.family, (v) => { st.family = v; render(); }, { 'aria-label': 'Sub-loss family' }),
        h('span', { class: 'lbl' }, 'Layer'),
        selectEl([{ value: 'all', label: 'all' }, ...[...new Set((current.sublosses || []).map((/** @type {any} */ r) => r.layer).filter((/** @type {any} */ x) => x !== null && x !== undefined))].sort()
          .map((l) => ({ value: String(l), label: `d${l}` }))], st.layer, (v) => { st.layer = v; render(); }, { 'aria-label': 'Decoder layer' }),
        h('label', { class: 'field', title: 'Log-scale y axis for losses and effective weights' },
          h('input', { type: 'checkbox', checked: st.logScale, onchange: (/** @type {Event} */ e) => { st.logScale = /** @type {HTMLInputElement} */ (e.target).checked; render(); } }),
          h('span', { class: 'lbl' }, 'log y')),
      );
    }
    bar.append(h('button', { class: 'btn btn-sm', onclick: () => openDoc(null), title: DOC }, 'Study doc'),
      h('button', { class: 'btn btn-sm', onclick: () => { ctx.client.invalidate?.(API); init(); } }, 'Reload'));
  };

  /** Inline doc viewer (study section or table of contents) at the top of the body. @param {string | null} section */
  const docHost = h('div');
  const openDoc = async (/** @type {string | null} */ section, /** @type {HTMLElement} */ host = docHost) => {
    clear(host);
    try {
      const res = await ctx.client.get(`${API}/doc`, section ? { section } : undefined);
      if (section) {
        host.append(h('div', { class: 'tl-small' }, `${res.path} › ${res.title} `, h('button', { class: 'btn btn-sm btn-ghost', onclick: () => clear(host) }, 'close')), renderMarkdown(res.markdown));
      } else {
        const list = h('div', { class: 'tl-doc' }, h('div', { class: 'tl-small' }, res.path, ' ', h('button', { class: 'btn btn-sm btn-ghost', onclick: () => clear(host) }, 'close')),
          (res.sections || []).filter((/** @type {any} */ s) => s.level <= 3).map((/** @type {any} */ s) => h('div', { style: `padding-left:${(s.level - 1) * 10}px` },
            h('a', { href: '#', onclick: (/** @type {Event} */ e) => { e.preventDefault(); openDoc(s.slug, host); } }, s.title))));
        host.append(list);
      }
    } catch (e) {
      host.append(h('div', { class: 'tl-small' }, `Study doc unavailable: ${/** @type {any} */ (e).message || e}`));
    }
  };

  /** Runs a region loader; on a real failure the region shows an error box, so the charts of the old view go too. @param {(signal: AbortSignal) => Promise<Node | null | undefined>} fn */
  const guarded = (fn) => region.run(async (signal) => {
    try {
      return await fn(signal);
    } catch (e) {
      if (!signal.aborted) destroyCharts();
      throw e;
    }
  });

  const init = () => guarded(async (signal) => {
    if (ctx.client.mode !== 'api') {
      destroyCharts();
      return empty('Training & Loss needs the backend', 'Start backend/run_backend.py; logs are read from artifacts/training/.');
    }
    const res = await ctx.client.get(`${API}/logs`, undefined, { signal, cache: false });
    logs = (res.logs || []).filter((/** @type {any} */ l) => !l.error);
    if (!logs.length) {
      renderBar();
      destroyCharts();
      return empty('No training logs under artifacts/training/', 'Generate examples: py -3.13 -I -B tools\\synth\\make_synthetic_training_log.py — or copy a Lightning csv/<name>/version_N folder there.');
    }
    if (!st.log || !logs.some((l) => l.name === st.log)) st.log = logs[0].name;
    return loadAnalysis(signal);
  });

  const load = () => guarded((signal) => loadAnalysis(signal));

  /** @param {AbortSignal} signal */
  const loadAnalysis = async (signal) => {
    const name = st.log;
    const [a, raw] = await Promise.all([
      ctx.client.get(`${API}/logs/${enc(name)}/analysis`, { profile: st.profile, max_points: 600 }, { signal }),
      ctx.client.get(`${API}/logs/${enc(name)}/series`, { max_points: 800 }, { signal }),
    ]);
    if (signal.aborted || disposed) return null;   // superseded: building charts nobody shows would leak them
    current = a;
    current.__raw = raw;
    renderBar();
    return renderNode();
  };

  const render = () => { if (!current || disposed) return; renderBar(); region.run(async () => renderNode()); };

  const renderNode = () => {
    destroyCharts();
    const a = current;
    const rows = filterRows(a.sublosses || [], { family: st.family, layer: st.layer });
    const x = a.series.steps || [];
    const sched = a.schedule || {};
    const vlines = [];
    for (const b of sched.epoch_boundaries || []) vlines.push({ x: b, color: 'rgba(138,150,166,0.35)', dash: [2, 4] });
    const wEnd = sched.warmup && sched.warmup.detected ? (sched.warmup.configured || sched.warmup.estimate) : null;
    if (isNum(wEnd)) vlines.push({ x: wEnd, color: '#ffb020', label: 'warmup end' });
    const grid = h('div', { class: 'tl-grid' });
    const node = h('div', null, docHost, grid);
    /** @param {string} title @param {(el: HTMLElement) => void} fill @param {{wide?: boolean, sub?: string, kind?: string}} [o] */
    const panel = (title, fill, o = {}) => {
      const el = h('div');
      fill(el);
      const c = card(title, el, { subtitle: o.sub, kind: o.kind, cls: o.wide ? 'tl-wide' : '' });
      grid.append(c);
      return el;
    };
    /** @param {HTMLElement} el @param {any} spec @param {any} [o] */
    const chart = (el, spec, o) => { charts.push(createStepChart(el, { vLines: vlines, ...spec }, o)); };

    // summary
    const s = a.summary || {};
    panel('Run', (el) => {
      el.append(kv([
        ['log', h('span', null, a.log, ' ', s.synthetic ? badge('synthetic', 'note', (a.meta && a.meta.note) || 'simulated values') : null)],
        ['description', s.description || '—'],
        ['profile', `${a.profile.label} (${a.profile.name})`],
        ['rows / steps', `${s.rows} rows, steps ${fmtStep(s.first_step)}–${fmtStep(s.last_step)}, log interval ${fmtNum(sched.log_interval)}`],
        ['sub-losses', `${(a.sublosses || []).length} in ${(s.tasks || []).join(', ') || '—'}`],
        ['columns', `log-sigma ${s.has_log_sigma ? 'yes' : 'no'} · LR ${s.has_lr ? 'yes' : 'no'} · grad norm ${s.has_grad_norm ? 'yes' : 'no'}`],
        ['equilibrium', `${a.equilibrium.at_equilibrium}/${a.equilibrium.n} sub-losses with q in [${a.equilibrium.band.join(', ')}]`],
        ['notes', (a.notes || []).length ? (a.notes || []).join('; ') : '—'],
      ]));
    });

    // alerts
    panel(`Alerts (${(a.alerts || []).length})`, (el) => {
      if (!(a.alerts || []).length) { el.append(empty('No alerts')); return; }
      for (const al of sortAlerts(a.alerts)) {
        const docEl = h('div');
        el.append(h('div', { class: `tl-alert sev-${al.severity}` },
          h('div', { class: 'tl-alert-head' }, badge(al.severity, severityKind(al.severity)), h('span', { class: 'tl-alert-title' }, al.title),
            badge(al.label, al.label === 'hypothesis' ? 'hyp' : 'neutral', 'evidence label'), h('span', { class: 'tl-small mono' }, al.id),
            ...(al.refs || []).map((/** @type {string} */ r) => badge(r, 'info')),
            h('button', { class: 'btn btn-sm btn-ghost', title: `${DOC} › ${al.doc}`, onclick: () => (docEl.firstChild ? clear(docEl) : openDoc(al.doc, docEl)) }, 'study ›')),
          h('p', { class: 'obs' }, al.observation),
          h('p', { class: 'why' }, al.explanation),
          h('p', { class: 'hint' }, al.hint),
          docEl));
      }
    }, { sub: 'severity · label (observation / correlation / derived / hypothesis) · references' });

    const logY = !!st.logScale;
    panel('Sub-losses L (unweighted)', (el) => chart(el, { x, series: seriesFor(a, 'L', rows), log: logY, empty: 'no unweighted sub-loss columns' }, { height: 220, note: 'single-batch samples' }), { wide: true });
    panel('Log-sigma s vs equilibrium s* = ½ ln(2L/c)', (el) => chart(el, {
      x, series: [...seriesFor(a, 's', rows), ...seriesFor(a, 's_eq', rows, { dash: [4, 3], suffix: ' s*' })], empty: 'no log-sigma (logged or derivable)',
    }, { height: 220, note: 'dashed: s*' }));
    panel('Effective weight W·e^{-2s}/c', (el) => chart(el, { x, series: seriesFor(a, 'eff', rows), log: logY }, { height: 220, note: 'multiplier on dL/dθ; → W/(2L) at equilibrium' }));
    panel('Contribution share per family', (el) => {
      const fs = familyShareSeries(a);
      chart(el, { x, series: fs.map((f) => ({ name: f.name, values: f.values, color: f.color })), yMin: 0, fmt: (/** @type {number} */ v) => fmtShare(v, 0) },
        { height: 220, note: 'share of Σ eff·L; tends to ΣW/total W' });
    });
    panel('Equilibrium ratio q = L·e^{-2s}/c', (el) => chart(el, {
      x, series: seriesFor(a, 'q_smooth', rows), log: true, refLines: [{ y: 0.5, label: 'q = ½', color: '#3ecf8e' }],
      bands: [{ y0: a.equilibrium.band[0], y1: a.equilibrium.band[1], color: 'rgba(62,207,142,0.10)' }],
    }, { height: 220, note: 'rolling median of L' }));

    // equilibrium table
    panel('Equilibrium table (tail = last 10 % of logged steps)', (el) => {
      const head = ['sub-loss', 'c', 'W', 'L', 's', 's*', 'q', 'eff', 'share', 'share at eq', 'implied fixed w', 'steps to eq', 'status'];
      const trs = rows.map((r) => {
        const stt = eqStatus(r, a.equilibrium.band);
        return [h('span', { title: `${r.id}\nW: ${r.W_source}\nc: ${r.c_source}\ns: ${r.s_source}` }, subLabel(r)), r.c, fmtNum(r.W), fmtNum(r.tail.L), fmtNum(r.tail.s), fmtNum(r.tail.s_eq),
          fmtNum(r.tail.q), fmtNum(r.tail.eff), fmtShare(r.tail.share), fmtShare(r.tail.share_at_equilibrium), fmtNum(r.tail.implied_fixed_weight),
          r.steps_to_equilibrium === null ? '—' : fmtStep(r.steps_to_equilibrium),
          h('span', { class: `tl-eq-${stt}` }, stt === 'eq' ? 'at eq' : stt === 'low' ? 'q < ½' : stt === 'high' ? 'q > ½' : '—')];
      });
      el.append(h('div', { class: 'tl-tbl-wrap' }, simpleTable(head, trs, { cls: 'compact num-right' })),
        h('div', { class: 'tl-small' }, a.equilibrium.explanation, ' Implied fixed weight = W/(2·L_tail): fixed weights reproducing the final UW balance.'));
    }, { wide: true });

    // LR schedule
    panel('LR schedule vs epoch length (F-04)', (el) => {
      const raw = a.__raw || { steps: [], series: {} };
      const lrCol = sched.lr_column;
      if (!lrCol || !raw.series[lrCol]) { el.append(empty('LR not logged', 'LearningRateMonitor writes lr-AdamW (MM/configs/run.py:522).')); return; }
      chart(el, { x: raw.steps, series: [{ name: lrCol, values: raw.series[lrCol], color: colorAt(0) }], log: logY }, { height: 180 });
      const w = sched.warmup || {};
      el.append(kv([
        ['peak', `${fmtNum(sched.peak_lr)} at step ${fmtStep(sched.peak_step)}`],
        ['warmup', w.detected ? `${fmtStep(w.configured || w.estimate)} steps (${w.method}; bracket ${fmtStep(w.lower_bound)}–${fmtStep(w.upper_bound)}), start factor ${fmtNum(w.start_factor)}` : 'not detected'],
        ['epoch length', sched.epoch_length ? `${fmtStep(sched.epoch_length)} (${sched.epoch_length_source})` : 'unknown'],
        ['warmup / epoch', `${fmtShare(sched.warmup_frac_of_epoch)} (intended ${fmtShare(sched.expected_warmup_frac, 0)}${sched.f04_predicted_warmup ? `; F-04 predicts ${sched.f04_predicted_warmup} steps` : ''})`],
        ['end', `final / peak ${fmtNum(sched.final_over_peak)}, ${sched.completed_frac ? fmtShare(sched.completed_frac, 0) + ' of planned steps' : ''}`],
      ]));
    });

    // clipping
    panel('Gradient norm and clipping', (el) => {
      const c = a.clipping || {};
      if (!c.available || !c.series) {
        el.append(empty('Gradient norm not logged', 'Log the pre-clip norm in on_before_optimizer_step (DC-T-17); clipping decides whether task weights and UW mass matter (F-36, F-83).'));
        return;
      }
      chart(el, { x: c.series.steps, series: [{ name: c.column, values: c.series.values, color: colorAt(2) }], log: true, refLines: [{ y: c.clip_val, label: `clip ${c.clip_val}` }] }, { height: 180 });
      el.append(kv([['clipped', `${fmtShare(c.frac_clipped, 0)} of logged steps`], ['median / p90', `${fmtNum(c.median_norm)} / ${fmtNum(c.p90_norm)}`], ['mean scale', fmtNum(c.mean_clip_scale)]]));
    });

    // totals
    panel('Totals', (el) => {
      const raw = a.__raw || { steps: [], series: {} };
      const cols = Object.keys(raw.series).filter((k) => !/^lr|grad/i.test(k));
      chart(el, { x: raw.steps, series: cols.map((k, i) => ({ name: k.replace(/^train_/, ''), values: raw.series[k], color: colorAt(i + 3) })), log: false },
        { height: 180, note: 'total includes ΣW·s; no_reg → ΣW/2 at equilibrium' });
    });

    // correlation
    panel('Correlation of Δlog L between sub-losses', (el) => {
      const cr = a.correlation || { ids: [], matrix: [] };
      const ids = cr.ids.filter((/** @type {string} */ id) => rows.some((r) => r.id === id));
      if (ids.length < 2) { el.append(empty('Not enough sub-losses')); return; }
      const idx = ids.map((/** @type {string} */ id) => cr.ids.indexOf(id));
      const byId = Object.fromEntries((a.sublosses || []).map((/** @type {any} */ r) => [r.id, r]));
      const vals = [];
      for (const i of idx) for (const j of idx) vals.push(cr.matrix[i][j] ?? 0);
      const labels = ids.map((/** @type {string} */ id) => subLabel(byId[id] || { name: id }));
      charts.push(createChart(el, 'heat', {
        rows: ids.length, cols: ids.length, values: vals, vmin: -1, vmax: 1, color: (/** @type {number} */ t) => divergingColor(t),
        rowLabels: labels, colLabels: labels.map(() => ''), tip: (/** @type {number} */ r, /** @type {number} */ c, /** @type {number} */ v) => `${labels[r]} vs ${labels[c]}: ${v.toFixed(2)}`,
      }, { height: Math.min(420, 40 + ids.length * 16), legend: false }));
      el.append(h('div', { class: 'tl-small' }, cr.method, '; negative pairs are gradient-conflict candidates (TL-CONFLICT).'));
    });

    // task balance + constants
    panel('Task balance and constants check', (el) => {
      const tb = a.task_balance || {};
      el.append(simpleTable(['task', 'task weight', 'ΣW', 'share', 'share at eq', 'emitted / registered', 'emitted w̄ mass'],
        Object.entries(tb).map(([t, v]) => [t, fmtNum(v.task_weight), fmtNum(v.W_sum), fmtShare(v.share_tail), fmtShare(v.share_at_equilibrium),
          `${v.emitted} / ${v.registered ?? '?'}`, fmtNum(v.emitted_w_bar_mass)]), { cls: 'compact num-right' }));
      const cc = a.constants_check || [];
      const bad = cc.filter((/** @type {any} */ c) => c.rel_diff !== null && c.rel_diff > 0.1);
      el.append(h('div', { class: 'tl-small', style: 'margin-top:6px' },
        cc.length ? `Constants check: W measured as (weighted − no_reg)/s for ${cc.length} sub-losses; ${bad.length ? `${bad.length} differ by > 10 % from the profile` : 'all match the profile'}.`
          : 'Constants check needs weighted_loss, weighted_loss_no_reg and log-sigma columns.'));
    });
    return node;
  };

  init();
  return {
    unmount() {
      disposed = true;
      region.abort();
      destroyCharts();
    },
  };
}
