// @ts-check
/**
 * Overview, the capture subject: run metadata, model facts, per-class TP/FP/FN, calibration, FP hypothesis counts and worst frames
 * (click to open in Detections) of the capture chosen in the top bar. tabs/overview.js decides when it is shown.
 */
import { h, fmt, fmtPct, debounce } from '../core/util.js';
import { modelInfo, className } from '../core/frameIndex.js';
import { palette } from '../core/colors.js';
import { card, kv, simpleTable, asyncRegion, empty, badge, noteBadge, slotKindBadge } from '../components/ui.js';
import { groupRangeText, radarKText } from '../core/profile.js';
import { fmtMetric, referenceTable } from '../core/referenceMetrics.js';
import { createChart } from '../components/charts.js';
import { nextEmpty } from './_shared.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

/** Cards the layout can hide (layouts add-on): [panel name, start of the card title]. Longest title first so "Model notes" is not read as "Model". */
const PANELS = /** @type {Array<[string, string]>} */ ([
  ['run', 'Run'], ['model', 'Model'], ['notes', 'Model notes'], ['totals', 'Totals'], ['per_class', 'Per class'], ['per_sector', 'Per FOV sector'],
  ['reference', 'Reference evaluator'], ['calibration', 'Calibration'], ['fp_hypotheses', 'FP hypothesis counts'], ['worst_frames', 'Worst frames'],
]);

/**
 * Layouts add-on: drop the cards the active layout hides and return a toggle bar (null while layouts are off).
 * @param {AppContext} ctx @param {HTMLElement} wrap @param {() => void} again
 */
function applyPanels(ctx, wrap, again) {
  const lay = ctx.layout ? ctx.layout('overview') : null;
  if (!lay || !lay.enabled) return null;
  const present = /** @type {Array<[string, string, boolean]>} */ ([]);
  for (const el of Array.from(wrap.querySelectorAll('[data-panel]'))) {
    const name = /** @type {HTMLElement} */ (el).dataset.panel;
    if (!name) continue;
    const label = PANELS.find((p) => p[0] === name)?.[1] || name;
    const on = lay.panel(name, true);
    present.push([name, label, on]);
    if (!on) el.remove();
  }
  present.sort((a, b) => PANELS.findIndex((p) => p[0] === a[0]) - PANELS.findIndex((p) => p[0] === b[0]));
  return h('div', { class: 'ov-panels', role: 'group', 'aria-label': 'Panels shown (saved in the layout)', style: 'display:flex;flex-wrap:wrap;gap:4px 10px;margin:0 0 8px;font-size:12px' },
    h('span', { class: 'dim' }, 'Panels:'),
    present.map(([name, label, on]) => h('label', { style: 'display:inline-flex;gap:3px;align-items:center' },
      h('input', { type: 'checkbox', checked: on, onchange: (/** @type {Event} */ e) => { lay.setPanel(name, /** @type {HTMLInputElement} */ (e.target).checked); again(); } }), label)));
}


/**
 * Draws the capture summary into `host` and follows the run, run B and the thresholds of the store.
 * @param {HTMLElement} host
 * @param {AppContext} ctx
 */
export function mountCapture(host, ctx) {
  const body = h('div', { class: 'tab-scroll' });
  host.append(body);
  const region = asyncRegion(body, { keepContentWhileLoading: true });

  /** @type {{destroy: () => void}[]} charts of the rendered view; destroyed on re-render and unmount so no ResizeObserver outlives them */
  let charts = [];
  const destroyCharts = () => { charts.forEach((c) => c.destroy()); charts = []; };
  const load = () => region.run(async (signal) => {
    try {
      return await loadView(signal);
    } catch (e) {
      if (!signal.aborted) destroyCharts();   // the region shows an error box: no chart of the old view stays alive (an aborted load keeps the old view)
      throw e;
    }
  });
  /** @param {AbortSignal} signal */
  const loadView = async (signal) => {
    const s = ctx.store.getState();
    if (!s.run) { destroyCharts(); return nextEmpty(ctx, 'capture'); }
    const [manifest, summary, runs, server] = await Promise.all([
      ctx.data.manifest(s.run, signal),
      ctx.data.summary(s.run, signal),
      ctx.client.runs({ signal }),
      ctx.data.serverProfile(s.run),
    ]);
    let summaryB = null;
    if (s.runB && s.runB !== s.run) {
      try {
        summaryB = await ctx.data.summary(s.runB, signal);
      } catch (e) {
        summaryB = null;
      }
    }
    /** @type {{destroy: () => void}[]} */
    const fresh = [];
    const node = renderCapture(ctx, manifest, summary, summaryB, runs, server, () => reload(), fresh);
    if (signal.aborted) { fresh.forEach((c) => c.destroy()); return node; }   // superseded: the node is dropped
    destroyCharts();
    charts = fresh;
    return node;
  };
  const reload = debounce(load, 50);
  const unsub = ctx.store.subscribe(() => reload(), (s) => [s.run, s.runB, s.filters.scoreThr, s.filters.distThr]);
  load();
  return {
    unmount() {
      unsub();
      reload.cancel();
      region.abort();
      destroyCharts();
    },
  };
}

/**
 * @param {AppContext} ctx @param {any} manifest @param {any} summary @param {any} summaryB @param {any[]} runs @param {any} server optional /profile response @param {() => void} [again] redraw after a panel toggle @param {{destroy: () => void}[]} [track] receives every chart created, so the caller can destroy them
 */
export function renderCapture(ctx, manifest, summary, summaryB, runs, server, again = () => {}, track = []) {
  const s = ctx.store.getState();
  const m = modelInfo(manifest, { server });
  const pal = palette();
  const src = manifest.source || {};
  const unsupported = Array.isArray(src.unsupported_tasks) ? src.unsupported_tasks : [];
  const runRow = (runs || []).find((r) => r.run_id === manifest.run_id) || {};
  const wrap = h('div', { class: 'grid-cards' });
  const about = h('div', { class: 'grid-cards' });   // who made this capture and how: one closed block at the end
  /** @param {string} name @param {HTMLElement} el @param {HTMLElement} [into] */
  const put = (name, el, into = wrap) => { el.dataset.panel = name; into.append(el); };

  put('run', card('Run', kv([
    ['run_id', h('span', { class: 'mono' }, manifest.run_id)],
    ['created', manifest.created],
    ['schema', `${manifest.schema} ${manifest.schema_version}`],
    ['source', src.kind === 'synthetic' ? badge('synthetic', 'warn', 'Synthetic data, not model output') : src.kind],
    ['config', src.config_name],
    ['checkpoint', src.checkpoint ?? '—'],
    ['checkpoint sha256', src.checkpoint_sha256 ? h('span', { class: 'mono trunc', title: src.checkpoint_sha256 }, src.checkpoint_sha256.slice(0, 16) + '…') : '—'],
    ['baseline manifest', src.reference_baseline_manifest_sha256 ? h('span', { class: 'mono trunc' }, String(src.reference_baseline_manifest_sha256).slice(0, 16) + '…') : '—'],
    ['capture level', src.capture_level],
    ['radar scans/sensor', radarKText(m.profile.radarAccumulation) ?? '—'],
    ...(m.profile.radarFilter ? [['radar point filter', `${m.profile.radarFilter} (experimental, points removed before the model)`]] : []),
    ['capture code', src.capture_code_version],
    ['sequences / frames', `${(manifest.sequences || []).length} / ${runRow.num_frames ?? (manifest.sequences || []).reduce((a, x) => a + (x.frames || []).length, 0)}`],
    ['notes', src.notes || '—'],
  ]), { cls: 'span-1' }), about);

  const p = m.profile;
  const caps = p.capabilities;
  const yes = (/** @type {boolean | null} */ v) => (v === null ? badge('unknown', 'neutral', 'Not in the manifest; decided from the first frame with tensors') : v ? badge('yes', 'tp') : badge('no', 'neutral'));
  put('model', card('Model', h('div', null,
    kv([
      ['config', p.configName ?? '—'],
      ['task / head', `${p.taskId ?? '—'} · ${p.headType ?? '—'}`],
      ['slot groups', h('span', null, ...p.slotGroups.map((g, i) => h('span', null, i ? ' + ' : '', slotKindBadge(g.kind, g.id), ` ${g.count} ${groupRangeText(g)}`)))],
      ['slots total', String(p.numSlots)],
      ['decoder layers', m.numLayers],
      ['embed dim', m.embedDim ?? '—'],
      ['classes', m.classes.join(', ')],
      ['cameras', m.cameras.map((c) => `${c.id} (${c.model}, ${c.image_size?.join('×')})`).join(', ')],
      ['feature maps', m.featureMaps.map((f) => f.id).join(', ')],
      ['BEV range', `x ${m.bevRange.x.join('..')} · y ${m.bevRange.y.join('..')} · z ${m.bevRange.z.join('..')} m`],
    ]),
    h('div', { class: 'section-title' }, `Capabilities ${p.explicit ? '(manifest, schema 1.1)' : '(schema 1.0 defaults)'}`),
    kv([
      ['temporal memory', h('span', null, yes(caps.temporal_memory), caps.temporal_memory ? ` top-${caps.memory_size}` : '')],
      ['cross-attention weights', yes(caps.cross_attn_weights)],
      ['sampling points / query', String(caps.num_sampling_points)],
      ['radar queries', yes(caps.radar_queries)],
      ['camera heads', yes(caps.camera_heads)],
      ['subclasses', yes(caps.subclasses)],
      ['self-attention captured', yes(caps.self_attention)],
    ]),
    p.warnings.length ? h('div', { class: 'warn-box' }, ...p.warnings.map((w) => h('div', null, w))) : null,
    unsupported.length ? h('div', { class: 'hint' }, `Skipped tasks: ${unsupported.map((/** @type {any} */ t) => `${t.task_id} (${t.reason})`).join(', ')}`) : null,
  ), { cls: 'span-1' }), about);

  put('notes', card('Model notes', p.notes.length
    ? h('div', null,
      h('ul', { class: 'notes-list' }, ...p.notes.map((n) => h('li', null, noteBadge(n), h('span', null, n.text), n.ref ? h('span', { class: 'note-ref' }, n.ref) : null))),
      h('div', { class: 'hint' }, `From the capture profile${p.profileName ? ` "${p.profileName}"` : ''} (manifest.model.notes). Model knowledge travels with the data; views show a note badge where it applies.`))
    : empty('No model notes for this run', 'Notes come from the capture profile matching the config (manifest.model.notes). Views stay neutral without them.'),
  { cls: 'span-1' }), about);

  const t = summary.totals || {};
  const tB = summaryB ? summaryB.totals || {} : null;
  /** @param {string} label @param {any} v @param {any} vb @param {(x: any) => string} f @param {boolean} higherIsBetter */
  const tile = (label, v, vb, f, higherIsBetter) => {
    let delta = null;
    if (vb !== null && vb !== undefined && v !== null && v !== undefined) {
      const d = vb - v;
      const good = higherIsBetter ? d > 0 : d < 0;
      delta = h('span', { class: `delta ${d === 0 ? '' : good ? 'good' : 'bad'}`, title: 'run B minus run A' }, `B ${d >= 0 ? '+' : ''}${f(d)}`);
    }
    return h('div', { class: 'stat' }, h('div', { class: 'stat-label' }, label), h('div', { class: 'stat-value' }, f(v)), delta);
  };
  // a raw recording has no labels (capture source scene): TP / FN / precision / recall are undefined, not zero
  const noGt = summary.has_gt === false;
  const tiles = noGt ? h('div', { class: 'stats' },
    tile('Detections', t.detections, null, (x) => String(x ?? '—'), true),   // no delta: nothing is better or worse without labels
    tile('Frames', t.frames ?? '—', null, (x) => String(x), true),
  ) : h('div', { class: 'stats' },
    tile('TP', t.tp, tB && tB.tp, (x) => String(x ?? '—'), true),
    tile('FP', t.fp, tB && tB.fp, (x) => String(x ?? '—'), false),
    tile('FN', t.fn, tB && tB.fn, (x) => String(x ?? '—'), false),
    tile('Precision', t.precision, tB && tB.precision, (x) => fmtPct(x), true),
    tile('Recall', t.recall, tB && tB.recall, (x) => fmtPct(x), true),
    tile('Frames', t.frames ?? '—', null, (x) => String(x), true),
  );
  put('totals', card(`Totals @ score ≥ ${s.filters.scoreThr}, dist ≤ ${s.filters.distThr} m`, noGt
    ? h('div', null, tiles, h('div', { class: 'hint' }, `${summary.no_gt_label || 'No ground truth'}: detections only; nothing to match them against.`))
    : tiles, { subtitle: summaryB ? `B = ${s.runB}` : 'observation', cls: 'span-2' }));

  const pc = summary.per_class || [];
  /** The rate with a bar on a fixed 0 to 1 scale. @param {number | null | undefined} x */
  const rate = (x) => (typeof x === 'number' ? h('span', { class: 'ov-rate' }, h('span', { 'aria-hidden': 'true' }, h('i', { style: `width:${100 * x}%` })), fmtPct(x)) : fmtPct(x));
  put('per_class', card('Per class', noGt
    ? simpleTable(['class', 'detections'], pc.map((/** @type {any} */ r) => [className(m.classes, r.cls), r.detections ?? 0]), { cls: 'num-right' })
    : simpleTable(['class', 'TP', 'FP', 'FN', 'precision', 'recall'], pc.map((/** @type {any} */ r) => [
      className(m.classes, r.cls), r.tp, r.fp, r.fn, rate(r.precision), rate(r.recall),
    ]), { cls: 'num-right' }), { kind: 'observation', cls: 'span-1' }));

  if (!noGt) {   // beside Per class: the way into the detections
    const worst = summary.worst_frames || [];
    put('worst_frames', card('Worst frames', worst.length ? h('table', { class: 'tbl clickable num-right' },
      h('thead', null, h('tr', null, ['sequence', 'frame', 'FP', 'FN', ''].map((x) => h('th', null, x)))),
      h('tbody', null, worst.map((/** @type {any} */ w) => h('tr', {
        tabindex: '0',
        onclick: () => ctx.navigate('detections', { seq: w.seq_id, frame: w.index, selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null }),
        onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') ctx.navigate('detections', { seq: w.seq_id, frame: w.index }); },
      }, h('td', { class: 'mono' }, w.seq_id), h('td', null, w.index), h('td', { class: 'c-fp' }, w.fp), h('td', { class: 'c-fn' }, w.fn), h('td', null, '→'))))) : empty('No frames'),
    { subtitle: 'click to open', cls: 'span-1' }));
  }

  const ps = summary.per_sector || [];
  if (!noGt && ps.length) {   // the reference's per-sector metrics (manifest fov_metric_ranges_deg), e.g. fc1 / radar-only
    const psB = new Map(((summaryB && summaryB.per_sector) || []).map((/** @type {any} */ r) => [r.sector, r]));
    put('per_sector', card('Per FOV sector', h('div', null,
      simpleTable(['sector', 'TP', 'FP', 'FN', 'precision', 'recall', ...(summaryB ? ['B precision', 'B recall'] : [])], ps.map((/** @type {any} */ r) => {
        const b = /** @type {any} */ (psB.get(r.sector));
        return [r.sector, r.tp, r.fp, r.fn, fmtPct(r.precision), fmtPct(r.recall), ...(summaryB ? [b ? fmtPct(b.precision) : '—', b ? fmtPct(b.recall) : '—'] : [])];
      }), { cls: 'num-right' }),
      h('div', { class: 'hint' }, 'The workbench\'s own numbers: one global matching, then every detection and GT box is bucketed by its azimuth into the sector (counter-clockwise from..to, x forward), so the rows add up to the totals. This is not the reference\'s per-sector evaluation, which matches and averages inside each sector (see Reference evaluator).')),
    { kind: 'observation', cls: 'span-1' }));
  }

  const ref = referenceTable(manifest.reference_metrics);
  if (ref && ref.rows.length) {   // the reference's own evaluator (run_capture --reference-metrics), clearly not the workbench's matcher
    const own = summary.totals || {};
    put('reference', card('Reference evaluator', h('div', null,
      simpleTable(['sector', 'subset', ...ref.columns.map((c) => c.label)], ref.rows.map((r) => [r.sector, r.subset, ...ref.columns.map((c) => fmtMetric(r.values[c.key]))]), { cls: 'num-right' }),
      h('div', { class: 'hint' }, `Numbers of the reference's own DetectionMetric (nuScenes protocol) on the same frames; the workbench's matcher is a separate implementation (precision ${fmtPct(own.precision)}, recall ${fmtPct(own.recall)} at its score threshold${ref.threshold !== null ? `; the reference filters predictions at ${ref.threshold}` : ''}), so the two are compared in trend, not digit by digit.`),
      ref.errors.length ? h('div', { class: 'lc-warn' }, `Evaluator problems: ${ref.errors.join('; ')}`) : null),
    { kind: 'observation', cls: 'span-1', subtitle: 'reference evaluator' }));
  }

  if (!noGt) {   // calibration and FP hypotheses need matching: not drawn for a recording
    const cal = summary.calibration || [];
    const calHost = h('div');
    const countHost = h('div');
    put('calibration', card('Calibration (objectness vs precision)', h('div', null, calHost, h('div', { class: 'hint' }, 'Detections per bin'), countHost,
      h('div', { class: 'hint' }, 'Dashed: ideal (precision = bin centre). All decoded top-K detections, no score threshold.')), { kind: 'correlation', cls: 'span-1' }));
    track.push(createChart(calHost, 'line', {
      xLabels: cal.map((/** @type {any} */ b) => `${fmt(b.bin_lo, 1)}`),
      series: [
        { name: 'precision', values: cal.map((/** @type {any} */ b) => b.precision), color: pal.accent },
        { name: 'ideal', values: cal.map((/** @type {any} */ b) => (b.bin_lo + b.bin_hi) / 2), color: pal.textDim, dash: [4, 3] },
      ],
      yMin: 0, yMax: 1, slots: true,
    }, { height: 170 }));
    track.push(createChart(countHost, 'bar', {
      xLabels: cal.map((/** @type {any} */ b) => `${fmt(b.bin_lo, 1)}`), labels: cal.map((/** @type {any} */ b) => `${fmt(b.bin_lo, 1)}`),
      series: [{ name: 'count', values: cal.map((/** @type {any} */ b) => b.count), color: pal.below }], fmt: (/** @type {number} */ v) => v.toFixed(0), ticks: 1,
    }, { height: 60 }));

    const hyp = Object.entries(summary.fp_hypotheses || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
    const hypHost = h('div');
    put('fp_hypotheses', card('FP hypothesis counts', h('div', null,
      hyp.length ? hypHost : empty('No FP hypotheses reported'),
      h('div', { class: 'hint' }, 'Rule-based suggestions, not causes. A detection can carry several hypotheses.')), { kind: 'hypothesis', cls: 'span-1' }));
    if (hyp.length) {
      track.push(createChart(hypHost, 'bar', {
        labels: hyp.map((x) => x[0]), series: [{ name: 'FPs', values: hyp.map((x) => Number(x[1])), color: pal.fp }], horizontal: true, fmt: (/** @type {number} */ v) => v.toFixed(0),
      }, { height: Math.max(90, hyp.length * 22) }));
    }
  }

  const seqs = manifest.sequences || [];
  const frames = runRow.num_frames ?? seqs.reduce((/** @type {number} */ a, /** @type {any} */ x) => a + (x.frames || []).length, 0);
  const identity = h('p', { class: 'ov-identity ov-capture-id' }, [
    manifest.run_id, src.config_name,
    src.checkpoint_sha256 ? `checkpoint ${String(src.checkpoint_sha256).slice(0, 12)}` : src.checkpoint ? `checkpoint ${String(src.checkpoint).split(/[\\/]/).pop()}` : '',
    `${seqs.length} sequence${seqs.length === 1 ? '' : 's'} / ${frames} frame${frames === 1 ? '' : 's'}`,
    `score >= ${s.filters.scoreThr}, within ${s.filters.distThr} m`,
  ].filter(Boolean).join(' · '), ' ', src.kind === 'synthetic' ? badge('synthetic', 'warn', 'Synthetic data, not model output') : null);
  const whole = h('div', null, wrap, h('details', { class: 'ov-about' }, h('summary', null, 'About this capture'), about));
  const panels = applyPanels(ctx, whole, again);
  if (!about.children.length) whole.querySelector('details')?.remove();
  return h('div', { class: 'ov-capture' }, identity, panels, whole);
}
