// @ts-check
/**
 * Overview: run metadata, model facts, per-class TP/FP/FN, calibration, FP hypothesis counts,
 * worst frames (click to open in Detections).
 */
import { h, fmt, fmtPct, debounce } from '../core/util.js';
import { modelInfo, className } from '../core/frameIndex.js';
import { palette } from '../core/colors.js';
import { card, kv, simpleTable, asyncRegion, empty, badge } from '../components/ui.js';
import { createChart } from '../components/charts.js';
import { sectionTitle } from './_shared.js';

/** @typedef {import('./registry.js').AppContext} AppContext */

/**
 * @param {HTMLElement} root
 * @param {AppContext} ctx
 */
export function mount(root, ctx) {
  const body = h('div', { class: 'tab-scroll' });
  root.append(h('div', { class: 'tab overview' }, body));
  const region = asyncRegion(body, { keepContentWhileLoading: true });

  const load = () => region.run(async (signal) => {
    const s = ctx.store.getState();
    if (!s.run) return empty('No run selected', 'Choose a run in the top bar.');
    const [manifest, summary, runs] = await Promise.all([
      ctx.data.manifest(s.run, signal),
      ctx.data.summary(s.run, signal),
      ctx.client.runs({ signal }),
    ]);
    let summaryB = null;
    if (s.runB && s.runB !== s.run) {
      try {
        summaryB = await ctx.data.summary(s.runB, signal);
      } catch (e) {
        summaryB = null;
      }
    }
    return render(ctx, manifest, summary, summaryB, runs);
  });
  const reload = debounce(load, 50);
  const unsub = ctx.store.subscribe(() => reload(), (s) => [s.run, s.runB, s.filters.scoreThr, s.filters.distThr]);
  load();
  return {
    unmount() {
      unsub();
      reload.cancel();
      region.abort();
    },
  };
}

/**
 * @param {AppContext} ctx @param {any} manifest @param {any} summary @param {any} summaryB @param {any[]} runs
 */
function render(ctx, manifest, summary, summaryB, runs) {
  const s = ctx.store.getState();
  const m = modelInfo(manifest);
  const pal = palette();
  const src = manifest.source || {};
  const runRow = (runs || []).find((r) => r.run_id === manifest.run_id) || {};
  const wrap = h('div', { class: 'grid-cards' });

  wrap.append(card('Run', kv([
    ['run_id', h('span', { class: 'mono' }, manifest.run_id)],
    ['created', manifest.created],
    ['schema', `${manifest.schema} ${manifest.schema_version}`],
    ['source', src.kind === 'synthetic' ? badge('synthetic', 'warn', 'Synthetic data, not model output') : src.kind],
    ['config', src.config_name],
    ['checkpoint', src.checkpoint ?? '—'],
    ['checkpoint sha256', src.checkpoint_sha256 ? h('span', { class: 'mono trunc', title: src.checkpoint_sha256 }, src.checkpoint_sha256.slice(0, 16) + '…') : '—'],
    ['baseline manifest', src.reference_baseline_manifest_sha256 ? h('span', { class: 'mono trunc' }, String(src.reference_baseline_manifest_sha256).slice(0, 16) + '…') : '—'],
    ['capture level', src.capture_level],
    ['capture code', src.capture_code_version],
    ['sequences / frames', `${(manifest.sequences || []).length} / ${runRow.num_frames ?? (manifest.sequences || []).reduce((a, x) => a + (x.frames || []).length, 0)}`],
    ['notes', src.notes || '—'],
  ]), { cls: 'span-1' }));

  wrap.append(card('Model', h('div', null,
    kv([
      ['queries', `${m.numLearned} learned [0,${m.numLearned}) + ${m.numMemory} memory [${m.numLearned},${m.numSlots})`],
      ['decoder layers', m.numLayers],
      ['embed dim', m.embedDim],
      ['classes', m.classes.join(', ')],
      ['cameras', m.cameras.map((c) => `${c.id} (${c.model}, ${c.image_size?.join('×')})`).join(', ')],
      ['feature maps', m.featureMaps.map((f) => f.id).join(', ')],
      ['BEV range', `x ${m.bevRange.x.join('..')} · y ${m.bevRange.y.join('..')} · z ${m.bevRange.z.join('..')} m`],
    ]),
    h('ul', { class: 'facts' },
      h('li', null, 'One 3D sampling point per query per layer, summed over sensors (F-12): there are ', h('b', null, 'no cross-attention weights'), '; the UI shows per-sensor sampled-vector norms instead.'),
      h('li', null, 'All layers sample around the same learned reference point (no iterative refinement, F-13); predictions are a clipped ±10 m residual.'),
      h('li', null, 'Memory = previous frame top-256 (F-32): active tracks can be evicted when they drop out of the top-256.'),
      h('li', null, 'Out-of-view camera samples add a constant vector (F-10); see the Microscope for per-camera validity.'),
    )), { cls: 'span-1' }));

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
  wrap.append(card(`Totals @ score ≥ ${s.filters.scoreThr}, dist ≤ ${s.filters.distThr} m`, h('div', { class: 'stats' },
    tile('TP', t.tp, tB && tB.tp, (x) => String(x ?? '—'), true),
    tile('FP', t.fp, tB && tB.fp, (x) => String(x ?? '—'), false),
    tile('FN', t.fn, tB && tB.fn, (x) => String(x ?? '—'), false),
    tile('Precision', t.precision, tB && tB.precision, (x) => fmtPct(x), true),
    tile('Recall', t.recall, tB && tB.recall, (x) => fmtPct(x), true),
    tile('Frames', t.frames ?? '—', null, (x) => String(x), true),
  ), { subtitle: summaryB ? `B = ${s.runB}` : 'observation', cls: 'span-2' }));

  const pc = summary.per_class || [];
  const pcCard = h('div');
  pcCard.append(simpleTable(['class', 'TP', 'FP', 'FN', 'precision', 'recall'], pc.map((/** @type {any} */ r) => [
    className(m.classes, r.cls), r.tp, r.fp, r.fn, fmtPct(r.precision), fmtPct(r.recall),
  ]), { cls: 'num-right' }));
  const pcChartHost = h('div');
  pcCard.append(pcChartHost);
  wrap.append(card('Per class', pcCard, { kind: 'observation', cls: 'span-1' }));
  createChart(pcChartHost, 'bar', {
    labels: pc.map((/** @type {any} */ r) => className(m.classes, r.cls)),
    series: [
      { name: 'TP', values: pc.map((/** @type {any} */ r) => r.tp), color: pal.tp },
      { name: 'FP', values: pc.map((/** @type {any} */ r) => r.fp), color: pal.fp },
      { name: 'FN', values: pc.map((/** @type {any} */ r) => r.fn), color: pal.fn },
    ],
    fmt: (/** @type {number} */ v) => v.toFixed(0),
  }, { height: 150 });

  const cal = summary.calibration || [];
  const calHost = h('div');
  wrap.append(card('Calibration (objectness vs precision)', h('div', null, calHost,
    h('div', { class: 'hint' }, 'Dashed: ideal (precision = bin centre). Right axis: detections per bin. All decoded top-K detections, no score threshold.')), { kind: 'correlation', cls: 'span-1' }));
  createChart(calHost, 'line', {
    xLabels: cal.map((/** @type {any} */ b) => `${fmt(b.bin_lo, 1)}`),
    series: [
      { name: 'precision', values: cal.map((/** @type {any} */ b) => b.precision), color: pal.accent },
      { name: 'ideal', values: cal.map((/** @type {any} */ b) => (b.bin_lo + b.bin_hi) / 2), color: pal.textDim, dash: [4, 3] },
    ],
    right: [{ name: 'count', values: cal.map((/** @type {any} */ b) => b.count), color: pal.below }],
    yMin: 0, yMax: 1, fmtRight: (/** @type {number} */ v) => v.toFixed(0),
  }, { height: 170 });

  const hyp = Object.entries(summary.fp_hypotheses || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
  const hypHost = h('div');
  wrap.append(card('FP hypothesis counts', h('div', null,
    hyp.length ? hypHost : empty('No FP hypotheses reported'),
    h('div', { class: 'hint' }, 'Rule-based suggestions, not causes. A detection can carry several hypotheses.')), { kind: 'hypothesis', cls: 'span-1' }));
  if (hyp.length) {
    createChart(hypHost, 'bar', {
      labels: hyp.map((x) => x[0]), series: [{ name: 'FPs', values: hyp.map((x) => Number(x[1])), color: pal.fp }], horizontal: true, fmt: (/** @type {number} */ v) => v.toFixed(0),
    }, { height: Math.max(90, hyp.length * 22) });
  }

  const worst = summary.worst_frames || [];
  wrap.append(card('Worst frames', worst.length ? h('table', { class: 'tbl clickable num-right' },
    h('thead', null, h('tr', null, ['sequence', 'frame', 'FP', 'FN', ''].map((x) => h('th', null, x)))),
    h('tbody', null, worst.map((/** @type {any} */ w) => h('tr', {
      tabindex: '0',
      onclick: () => ctx.navigate('detections', { seq: w.seq_id, frame: w.index, selectedDet: null, selectedQuery: null, selectedTrack: null, selectedGt: null }),
      onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') ctx.navigate('detections', { seq: w.seq_id, frame: w.index }); },
    }, h('td', { class: 'mono' }, w.seq_id), h('td', null, w.index), h('td', { class: 'c-fp' }, w.fp), h('td', { class: 'c-fn' }, w.fn), h('td', null, '→'))))) : empty('No frames'),
  { subtitle: 'click to open', cls: 'span-1' }));

  return h('div', null, sectionTitle(`Run ${manifest.run_id}`), wrap);
}
