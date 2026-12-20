// @ts-check
/**
 * Regression check (negative effects) tab (backend ext/negative_effects.py, features/negative_effects.md): does variant run B hurt anything
 * that baseline run A got right? Run A and run B are the header's pickers (the same as Compare). The tab shows the verdict, the recall table
 * (class x range x static / moving x sector, paired bootstrap interval of the difference, colour-coded), the new misses and new hits with
 * a link to the frame in Compare, the control-set rule, the first-detection delay per GT track and the false positives per class.
 * Built with DOM nodes and text nodes only (no markup strings). Pure logic: negative_effects_logic.js; client: negative_effects_api.js.
 */
import { h, clear, downloadBlob, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, badge, segmented, simpleTable } from '../../components/ui.js';
import { DataTable } from '../../components/DataTable.js';
import { NegativeEffectsApi } from './negative_effects_api.js';
import {
  changeRows, comparabilityLines, controlLine, controlTrackRows, firstDetectionSummary, fpRows, framePatch, lateRows, paramsLine, recallRows,
  reportBody, reportKey, reportMarkdown, statusCounts, statusInfo, velocityLine, verdictView, LABEL,
} from './negative_effects_logic.js';

/** @typedef {import('../registry.js').AppContext} AppContext */

/** @param {HTMLElement} root @param {AppContext} ctx */
export function mount(root, ctx) {
  const ts = ctx.tabState('negative_effects');
  ts.scope = ts.scope || 'cells';
  ts.controlText = ts.controlText ?? '';
  const api = new NegativeEffectsApi(ctx.client.base || '');
  /** @type {any} */ let doc = null;
  /** @type {string | null} */ let docKey = null;
  /** @type {any} */ let check = null;
  /** @type {any} */ let failure = null;
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {Array<{destroy?: () => void}>} */ let live = [];
  let disposed = false;
  let gen = 0;

  const toolbar = h('div', { class: 'tab-toolbar ne-toolbar' });
  const main = h('div', { class: 'ne-main' });
  root.append(h('div', { class: 'tab ne-tab' }, toolbar, h('div', { class: 'tab-body tab-scroll' }, main)));

  const abortAll = () => { if (ctl) ctl.abort(); ctl = new AbortController(); return ctl.signal; };
  const destroyLive = () => { for (const l of live) if (l.destroy) l.destroy(); live = []; };
  const runs = () => { const s = ctx.store.getState(); return { a: s.run, b: s.runB }; };
  /** The header's thresholds: the report uses the same ones as every other tab. */
  const thr = () => { const f = ctx.store.getState().filters || {}; return { scoreThr: f.scoreThr, distThr: f.distThr }; };

  const drawToolbar = () => {
    clear(toolbar);
    const { a, b } = runs();
    const ctrl = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm ne-control', value: ts.controlText, placeholder: 'control sequences, e.g. seq_0003 seq_0007', 'aria-label': 'control set',
      title: 'Sequences where the variant must not lose a single object that the baseline detects (acceptance rule: zero new misses)' }));
    ctrl.addEventListener('change', () => { ts.controlText = ctrl.value; });
    toolbar.append(
      h('span', { class: 'ne-runs' }, h('span', { class: 'fb-label' }, 'A (baseline) '), h('b', null, a || '—'), '  ', h('span', { class: 'fb-label' }, 'B (variant) '), h('b', null, b || '—')),
      h('span', { class: 'hint' }, 'choose both in the header'), ctrl,
      h('button', { class: 'btn btn-sm btn-primary', disabled: !a || !b || !check || !!(check && check.error), title: 'Run the regression check on the common frames of both runs', onclick: () => { ts.controlText = ctrl.value; load(false); } }, 'Run check'),
      h('button', { class: 'btn btn-sm', disabled: !doc, title: 'Recompute, ignoring the cached result', onclick: () => { ts.controlText = ctrl.value; load(true); } }, 'Recompute'),
      h('button', { class: 'btn btn-ghost btn-sm', disabled: !doc, onclick: () => doc && downloadBlob(`regression_${doc.run_b}_vs_${doc.run_a}.md`, reportMarkdown(doc), 'text/markdown') }, 'Export (Markdown)'));
  };

  /** @param {string} msg */
  const busy = (msg) => { destroyLive(); clear(main); main.append(h('div', null, loading(msg), h('div', { class: 'hint ne-progress' }))); };

  const verdictCard = () => {
    const v = verdictView(doc);
    const cc = statusCounts(doc);
    return card('Verdict', [
      h('div', { class: `ne-verdict ne-verdict-${v.kind}`, role: 'status' }, badge(v.status, v.kind), ' ', h('b', null, v.headline)),
      h('ul', { class: 'ne-reasons' }, v.reasons.map((/** @type {string} */ r) => h('li', null, r))),
      h('div', { class: 'hint' }, paramsLine(doc)),
      h('div', { class: 'hint' }, comparabilityLines(doc).join('. ') + '.'),
      h('div', { class: 'hint' }, velocityLine(doc)),
      h('div', { class: 'hint' }, `Recall cells (screened, not tested): ${cc.review || 0} under review, ${cc.better || 0} better, ${cc.ok || 0} within noise, ${cc.too_few || 0} too few${cc.no_interval ? `, ${cc.no_interval} without interval` : ''}.`),
      ...doc.notes.map((/** @type {string} */ n) => h('div', { class: 'hint' }, n)),
    ], { kind: 'measured', subtitle: LABEL });
  };

  const recallCard = () => {
    const host = h('div', { class: 'ne-table' });
    const table = new DataTable(host, {
      columns: [
        { key: 'class', label: 'class / group', width: 'minmax(80px, 1fr)' }, { key: 'range', label: 'range (m)', width: 80 },
        { key: 'motion', label: 'motion', width: 70 }, { key: 'sector', label: 'sector', width: 90 },
        { key: 'n', label: 'GT n', width: 60, align: 'right', title: 'GT objects (object-frames) in the cell' },
        { key: 'recall_a', label: 'recall A', width: 72, align: 'right', render: (/** @type {any} */ r) => r.recall_a_text },
        { key: 'recall_b', label: 'recall B', width: 72, align: 'right', render: (/** @type {any} */ r) => r.recall_b_text },
        { key: 'delta', label: 'B - A', width: 80, align: 'right', render: (/** @type {any} */ r) => h('span', { class: r.cls_name }, r.delta_text) },
        { key: 'ci', label: '95 % interval', width: 140, align: 'right', sortable: false, render: (/** @type {any} */ r) => h('span', { class: r.cls_name }, r.ci_text) },
        { key: 'status', label: 'status', width: 100, render: (/** @type {any} */ r) => { const s = statusInfo(r.status); return badge(s.text, s.kind, s.title); } },
      ],
      getId: (/** @type {any} */ r) => r.id, ariaLabel: 'recall table', sort: { key: 'delta', dir: 1 }, searchable: true, searchPlaceholder: 'Filter (class, range, sector)…',
      rowClass: (/** @type {any} */ r) => (r.status === 'worse' ? 'ne-row-worse' : ''),
      toolbar: [segmented([{ value: 'cells', label: 'cells' }, { value: 'rollups', label: 'class / group / overall' }, { value: 'flagged', label: 'flagged only' }], ts.scope,
        (v) => { ts.scope = v; table.setRows(recallRows(doc, { scope: v })); }, 'recall scope')],
    });
    live.push(table);
    table.setRows(recallRows(doc, { scope: ts.scope }));
    return card('Recall per class x range x static / moving x sector', [host,
      h('div', { class: 'hint' }, `Interval: paired bootstrap of recall B minus recall A over whole sequences (${doc.recall.resamples} resamples, fixed seed, ${(doc.recall.level * 100).toFixed(0)} %). `
        + `"worse" = the whole interval is below -${(doc.recall.margin * 100).toFixed(0)} pp; class, group (moving pedestrians, stopped in-lane vehicles) and overall rows fail with their plain interval; a single cell fails only when its Bonferroni-adjusted interval is below -margin too, otherwise it is "review". `
        + `Rows with fewer than ${doc.recall.min_n} GT objects or in fewer than ${doc.recall.min_sequences} sequences are "too few": no interval, not judged.`)], { kind: 'measured' });
  };

  /** @param {'new_misses' | 'new_hits'} kind @param {string} title */
  const changesCard = (kind, title) => {
    const host = h('div', { class: 'ne-table' });
    const table = new DataTable(host, {
      columns: [
        { key: 'seq', label: 'sequence', width: 'minmax(90px, 1fr)' }, { key: 'frame', label: 'frame', width: 70, align: 'right' }, { key: 'class', label: 'class', width: 100 },
        { key: 'range', label: 'range (m)', width: 90, align: 'right', format: (/** @type {any} */ v) => String(v) }, { key: 'track', label: 'track', width: 70, align: 'right' },
        { key: 'where', label: 'set', width: 70 },
        { key: 'open', label: 'open', width: 150, sortable: false, render: (/** @type {any} */ r) => h('span', null,
          h('button', { class: 'link', title: 'Open this frame in Compare (A against B)', onclick: (/** @type {Event} */ e) => { e.stopPropagation(); ctx.navigate('compare', framePatch(r)); } }, 'Compare'), ' ',
          h('button', { class: 'link', title: 'Open this frame in Detections (run A) with the GT object selected', onclick: (/** @type {Event} */ e) => { e.stopPropagation(); ctx.navigate('detections', { ...framePatch(r), selectedGt: r.gt_id, selectedDet: null, selectedQuery: null, selectedTrack: null }); } }, 'Detections')) },
      ],
      getId: (/** @type {any} */ r) => r.id, ariaLabel: title, searchable: true, searchPlaceholder: 'Filter…', onActivate: (/** @type {any} */ r) => ctx.navigate('compare', framePatch(r)),
    });
    live.push(table);
    const rows = changeRows(doc, kind);
    table.setRows(rows);
    const total = doc.changes[kind === 'new_misses' ? 'n_new_misses' : 'n_new_hits'];
    const ctlTracks = kind === 'new_misses' ? controlTrackRows(doc) : [];
    return card(title, [kind === 'new_misses' ? controlBanner() : null,
      ctlTracks.length ? simpleTable(['control sequence', 'GT track', 'class', 'what', 'first frame', ''], ctlTracks.map((t) => [t.seq, t.track, t.class, t.what, t.frame,
        h('button', { class: 'link', onclick: () => ctx.navigate('compare', framePatch({ seq: t.seq, frame: t.frame })) }, 'Compare')])) : null,
      host,
      h('div', { class: 'hint' }, `${total} object-frame(s) in total${rows.length < total ? `, the first ${rows.length} listed (control set first)` : ''}; they are information. The control rule counts GT tracks. Double-click a row to open the frame in Compare.`)],
    { kind: 'measured', subtitle: kind === 'new_misses' ? 'GT objects detected in A and missed in B' : 'GT objects missed in A and detected in B' });
  };

  const controlBanner = () => { const c = controlLine(doc); return h('div', { class: `ne-control-line ne-verdict-${c.kind}`, role: 'status' }, badge(c.kind === 'tp' ? 'pass' : c.kind === 'fp' ? 'fail' : 'n/a', c.kind), ' ', c.text); };

  const firstDetectionCard = () => {
    const fd = doc.first_detection;
    if (!fd.has_tracks) return card('First detection', empty('No GT track ids', 'The GT of these runs has no track ids: first-detection delay needs tracks.'), { kind: 'measured' });
    const sum = firstDetectionSummary(doc);
    const lateHost = h('div', { class: 'ne-table' });
    const late = new DataTable(lateHost, {
      columns: [
        { key: 'seq', label: 'sequence', width: 'minmax(90px, 1fr)' }, { key: 'track', label: 'track', width: 60, align: 'right' }, { key: 'class', label: 'class', width: 100 },
        { key: 'group', label: 'group', width: 130 }, { key: 'a_text', label: 'A: first detection', width: 190, sortable: false }, { key: 'b_text', label: 'B: first detection', width: 190, sortable: false },
        { key: 'delta_text', label: 'B later by', width: 130, value: (/** @type {any} */ r) => (r.delta_frames === null ? 1e9 : r.delta_frames) },
        { key: 'open', label: 'open', width: 90, sortable: false, render: (/** @type {any} */ r) => h('button', { class: 'link', title: 'Open the first frame of the track in Compare', onclick: () => ctx.navigate('compare', framePatch({ seq: r.seq, frame: r.first_frame })) }, 'Compare') },
      ],
      getId: (/** @type {any} */ r) => r.id, ariaLabel: 'tracks B detects later', searchable: true, searchPlaceholder: 'Filter…',
    });
    live.push(late);
    late.setRows(lateRows(doc));
    return card('First detection per GT track', [
      simpleTable(['group / class', 'tracks', 'detected A', 'detected B', 'lost in B', 'B later', 'median delay A (fr)', 'median delay B (fr)', 'B - A (median)', 'range at first detection A -> B'],
        sum.map((s) => [s.name_text, s.tracks, s.detected_a, s.detected_b, s.lost, s.later, s.delay_a_text, s.delay_b_text, s.delta_text, s.range_text])),
      h('div', { class: 'hint' }, `★ = priority groups: moving pedestrians (stored speed above the moving threshold) and vehicles that stand (speed below the moving threshold) in the ego lane at their first appearance. Delay counts from the first common frame in which the GT track exists to the first frame in which it is a TP.`),
      h('h4', null, `Tracks where B detects later or not at all (${fd.n_later})`), lateHost,
    ], { kind: 'measured' });
  };

  const fpCard = () => card('False positives per class', [simpleTable(['class', 'FP A', 'FP B', 'delta', 'per frame A', 'per frame B', 'flag'],
    fpRows(doc).map((r) => [r.class, r.fp_a, r.fp_b, r.delta_text, r.per_frame_a, r.per_frame_b, r.flag ? badge(r.flag, r.kind) : ''])),
  h('div', { class: 'hint' }, `Over ${doc.fp.frames} common frames. Flag "more FP": at least the minimum number of extra FP and more than the relative tolerance above A (settings negative_effects.fp_*). It does not enter the verdict: read it next to the recall table.`)], { kind: 'measured' });

  function render() {
    destroyLive();
    clear(main);
    const { a, b } = runs();
    if (!a || !b) { main.append(empty('Choose two runs', 'Pick the baseline run (A) and the variant run (B) in the header.')); return; }
    if (check && check.error) { main.append(errorBox(check.error)); return; }
    if (!doc) {
      if (failure) main.append(errorBox(failure, () => load(false)));
      main.append(empty('Ready', check ? `${check.sequences.length} common sequences, ${check.frames_common} common frames. Press "Run check".` : 'Checking the runs…'));
      return;
    }
    main.append(verdictCard(), recallCard(), changesCard('new_misses', 'New misses'), changesCard('new_hits', 'New hits'), firstDetectionCard(), fpCard());
  }

  /** The report job. The comparability check of precheck() stays valid: a failed report never disables "Run check". @param {boolean} force */
  async function load(force) {
    const { a, b } = runs();
    if (!a || !b || !check || check.error) return;
    const key = reportKey(a, b, ts, thr());
    if (!force && doc && docKey === key) { drawToolbar(); render(); return; }
    const my = ++gen;
    const signal = abortAll();
    failure = null;
    try {
      busy('Regression check');
      const res = await api.report({ ...reportBody(a, b, ts, thr()), ...(force ? { force: true } : {}) }, { signal, onJob: (/** @type {any} */ job) => {
        const p = (job && job.progress) || {};
        const el = main.querySelector('.ne-progress');
        if (el) el.textContent = `${job.state}${p.total ? ` ${p.done}/${p.total} chunks` : ''}`;
      } });
      if (my !== gen || disposed) return;
      doc = res;
      docKey = key;
    } catch (e) {
      if (my !== gen || isAbortError(e) || disposed) return;
      doc = null; docKey = null; failure = e;
    }
    drawToolbar();
    render();
  }

  /** Only the cheap comparability check runs when the header (runs, thresholds) changes: the job starts on "Run check". */
  async function precheck() {
    const { a, b } = runs();
    doc = null; docKey = null; check = null; failure = null;
    if (!a || !b) { drawToolbar(); render(); return; }
    const my = ++gen;
    const signal = abortAll();
    drawToolbar();
    busy('Comparing the runs');
    try {
      const info = await api.info({ signal });
      if (my !== gen || disposed) return;
      check = info && info.enabled === false ? { error: new Error('The regression check is switched off (setting negative_effects.enabled).') } : await api.check(a, b, thr(), { signal });
    } catch (e) {
      if (isAbortError(e) || disposed) return;
      check = { error: e };
    }
    if (my !== gen || disposed) return;
    drawToolbar();
    render();
  }

  const unsub = ctx.store.subscribe(() => { if (!disposed) precheck(); }, (s) => [s.run, s.runB, s.filters && s.filters.scoreThr, s.filters && s.filters.distThr]);
  precheck();
  return {
    unmount() {
      disposed = true;
      gen++;
      if (ctl) ctl.abort();
      if (typeof unsub === 'function') unsub();
      destroyLive();
      clear(root);
    },
  };
}
