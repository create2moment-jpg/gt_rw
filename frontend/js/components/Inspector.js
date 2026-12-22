// @ts-check
/**
 * Right-hand inspector: shows the selected detection / GT / query / track in every tab
 * (linked selection). Loads tensors only when a query is selected.
 */
import { h, clear, fmt, fmtVec, debounce, isAbortError } from '../core/util.js';
import { egoDistance } from '../core/geometry.js';
import { className } from '../core/frameIndex.js';
import { palette, layerColor } from '../core/colors.js';
import { queryFromTensors } from '../api/data.js';
import { kv, empty, hypBadge, errorBox, badge } from './ui.js';
import { applyPick, statusBadge, slotBadge, setVerdict, verdictKey } from '../tabs/_shared.js';

/** @typedef {import('../tabs/registry.js').AppContext} AppContext */

/**
 * @param {HTMLElement} container
 * @param {AppContext} ctx
 */
export function mountInspector(container, ctx) {
  const head = h('div', { class: 'insp-head' }, h('span', { class: 'insp-title' }, 'Inspector'));
  const body = h('div', { class: 'insp-body', 'aria-live': 'polite' });
  container.append(head, body);
  /** @type {AbortController | null} */
  let ctl = null;

  const render = async () => {
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    const s = ctx.store.getState();
    if (!s.run || !s.seq) {
      clear(body);
      body.append(empty('Nothing loaded'));
      return;
    }
    try {
      const b = await ctx.data.current({ signal, tensors: s.selectedQuery !== null });
      if (signal.aborted || !b) return;
      clear(body);
      const pal = palette();
      body.append(h('div', { class: 'insp-frame mono' }, `${b.run} · ${b.seq} · f${b.index}`),
        b.model.profile?.headType === 'none' ? h('div', { class: 'insp-counts' }, h('span', { class: 'dim' }, `${(b.frame.gt || []).length} labels, no model`))
          : b.fi.frame.analysis?.labelled === false
          // no GT in this run: TP/FP/FN would be meaningless (every detection would count as FP)
          ? h('div', { class: 'insp-counts' },
            h('span', { class: 'dim' }, 'no GT'), h('span', {}, `${b.fi.counts.tp + b.fi.counts.fp} detections`),
            h('span', { class: 'dim' }, `below ${b.fi.counts.below}`))
          : h('div', { class: 'insp-counts' },
            h('span', { class: 'c-tp' }, `TP ${b.fi.counts.tp}`), h('span', { class: 'c-fp' }, `FP ${b.fi.counts.fp}`),
            h('span', { class: 'c-fn' }, `FN ${b.fi.counts.fn}`), h('span', { class: 'dim' }, `below ${b.fi.counts.below}`)));
      const any = s.selectedDet !== null || s.selectedGt !== null || s.selectedQuery !== null || s.selectedTrack !== null;
      if (!any) {
        body.append(empty('No selection', 'Click a box, point or row. Selections are linked across all tabs.'));
        return;
      }
      body.append(h('div', { class: 'row' }, h('button', { class: 'btn btn-sm btn-ghost', onclick: () => ctx.store.clearSelection(), title: 'Esc' }, 'Clear selection')));
      if (s.selectedDet !== null) {
        const d = b.fi.detById.get(s.selectedDet);
        const a = b.fi.detAna.get(s.selectedDet);
        if (d) {
          body.append(h('section', { class: 'insp-sec' },
            h('h4', null, `Detection ${d.id} `, statusBadge(a ? a.status : '?')),
            kv([
              ['class', className(b.model.classes, d.cls)],
              ['score', fmt(d.score, 3)],
              ['centre', fmtVec(d.center, 2)],
              ['size l,w,h', fmtVec(d.size, 2)],
              ['yaw', fmt(d.yaw, 3)],
              ['velocity', fmtVec(d.velocity, 2)],
              ['range', `${fmt(egoDistance(d.center), 1)} m`],
              ['slot', slotBadge(d.query, b.model.profile)],
              ['track', d.track_id >= 0 ? String(d.track_id) : 'none'],
              [a && a.status === 'TP' ? 'matched GT' : 'nearest GT', a && a.gt_id !== null && a.gt_id !== undefined ? h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'gt', id: a.gt_id }) }, `gt ${a.gt_id} · ${fmt(a.dist)} m · IoU ${fmt(a.iou_bev)}`) : 'none'],
            ]),
            a && a.hypotheses && a.hypotheses.length ? h('div', { class: 'hyp-list' }, ...a.hypotheses.map((/** @type {any} */ x) => hypBadge(x, {
              verdict: s.session.verdicts[verdictKey(s, d.id, x.code)] || null,
              onVerdict: (v) => setVerdict(ctx, d.id, x.code, v),
            }))) : null,
            h('div', { class: 'row' },
              h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('investigation') }, 'Investigate'),
              h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('microscope') }, 'Microscope'),
              h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('attention') }, 'Attention'),
              d.track_id >= 0 ? h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('tracking') }, 'Track') : null)));
        }
      }
      if (s.selectedGt !== null) {
        const g = b.fi.gtById.get(s.selectedGt);
        const a = b.fi.gtAna.get(s.selectedGt);
        const noModel = b.model.profile?.headType === 'none';      // sensor data without a model: a label is no miss
        if (g) {
          body.append(h('section', { class: 'insp-sec' },
            h('h4', null, `GT ${g.id} `, noModel ? null : statusBadge(a ? a.status : g.ignore ? 'IGNORED' : '?')),
            kv([
              ['class', className(b.model.classes, g.cls)],
              ['GT track', g.track_id],
              ['centre', fmtVec(g.center, 2)],
              ['size', fmtVec(g.size, 2)],
              ['range', `${fmt(egoDistance(g.center), 1)} m`],
              ['label', `${g.manual ? 'manual' : 'auto'}${g.ignore ? ' · ignore' : ''}`],
              ...(noModel ? [] : /** @type {[string, any][]} */ ([['nearest same-class det', a && a.nearest_det_dist !== null && a.nearest_det_dist !== undefined ? `${fmt(a.nearest_det_dist)} m${a.nearest_det_id !== undefined && a.nearest_det_id !== null ? ' (det ' + a.nearest_det_id + ')' : ''}` : 'none'],
              ['nearest any det', a && a.nearest_any_det_id !== undefined && a.nearest_any_det_id !== null ? h('button', { class: 'link', onclick: () => applyPick(ctx, b, { type: 'det', id: a.nearest_any_det_id }) }, `det ${a.nearest_any_det_id} · ${fmt(a.nearest_any_det_dist)} m · score ${fmt(a.nearest_any_det_score)}`) : '—']])),
            ]),
            a && a.status === 'FN' && !noModel ? h('div', { class: 'row' }, h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('investigation') }, 'Investigate miss')) : null));
        }
      }
      if (s.selectedQuery !== null) {
        const q = queryFromTensors(b.tensors, s.selectedQuery, b.model.numLayers);
        const sec = h('section', { class: 'insp-sec' }, h('h4', null, `Query slot ${s.selectedQuery} `, slotBadge(s.selectedQuery, b.model.profile)));
        if (!q || q.layers[0].score === null) sec.append(empty('Query tensors not captured', b.tensorError || undefined));
        else {
          sec.append(kv([
            ['track id', q.track_id === null ? '—' : q.track_id < 0 ? 'inactive' : String(q.track_id)],
            ['misses', q.num_misses ?? '—'],
            ['ref point', fmtVec(q.ref_point, 1)],
          ]));
          sec.append(h('table', { class: 'tbl compact num-right' },
            h('thead', null, h('tr', null, ['L', 'score', 'cls', 'x', 'y', 'valid cams'].map((x) => h('th', null, x)))),
            h('tbody', null, ...q.layers.map((l, i) => h('tr', { class: i === s.layer ? 'row-active' : '' },
              h('td', { style: `color:${layerColor(i, pal)}` }, `L${i}`), h('td', null, fmt(l.score)), h('td', null, className(b.model.classes, l.cls ?? -1)),
              h('td', null, l.center ? fmt(l.center[0], 1) : '—'), h('td', null, l.center ? fmt(l.center[1], 1) : '—'),
              h('td', null, l.cam_valid ? String(l.cam_valid.reduce((x, y) => x + y, 0)) : '—'))))));
        }
        sec.append(h('div', { class: 'row' },
          h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('microscope') }, 'Microscope'),
          h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('attention') }, 'Attention'),
          h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('queries') }, 'Queries')));
        body.append(sec);
      }
      if (s.selectedTrack !== null) {
        const ds = b.fi.detByTrack.get(s.selectedTrack) || [];
        body.append(h('section', { class: 'insp-sec' },
          h('h4', null, `Track ${s.selectedTrack}`),
          kv([['in this frame', ds.length ? ds.map((d) => `det ${d.id}`).join(', ') : badge('not present', 'warn')]]),
          h('div', { class: 'hint' }, 'Frame stepping follows this track.'),
          h('div', { class: 'row' }, h('button', { class: 'btn btn-sm', onclick: () => ctx.navigate('tracking') }, 'Open in Tracking'))));
      }
    } catch (err) {
      if (isAbortError(err)) return;
      clear(body);
      body.append(errorBox(err, () => render()));
    }
  };
  const rerender = debounce(render, 40);
  const unsub = ctx.store.subscribe(() => rerender(), (s) => [s.run, s.seq, s.frame, s.selectedDet, s.selectedGt, s.selectedQuery, s.selectedTrack, s.layer, s.filters.scoreThr, s.filters.distThr, s.session.verdicts]);
  render();
  return {
    dispose() {
      unsub();
      rerender.cancel();
      if (ctl) ctl.abort();
    },
    refresh: () => render(),
  };
}
