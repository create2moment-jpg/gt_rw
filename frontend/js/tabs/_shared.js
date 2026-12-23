// @ts-check
/**
 * Helpers shared by tabs: frame watching with cancellation, linked picking, filter toolbar,
 * hypothesis verdicts, small formatting helpers.
 */
import { h, clear, debounce, isAbortError, fmt } from '../core/util.js';
import { linkFromDetection, linkFromGt, linkFromQuery, linkFromTrack } from '../core/selection.js';
import { DET_STATUSES, GT_STATUSES } from '../core/filters.js';
import { palette, statusColor, classColor } from '../core/colors.js';
import { loading, empty, errorBox, chips, segmented, badge, slotKindBadge } from '../components/ui.js';
import { groupOfSlot, groupRangeText, slotTypeOptions } from '../core/profile.js';
import { developerMode } from '../core/mode.js';
import { openCommand } from './ext/open_command.js';
import { openPaths } from './settings_paths_logic.js';

/** @typedef {import('./registry.js').AppContext} AppContext */
/** @typedef {import('../api/data.js').FrameBundle} FrameBundle */
/** @typedef {import('../core/store.js').AppState} AppState */

/**
 * Reload when run/seq/frame/thresholds (and optional extra keys) change. Aborts stale loads.
 * @param {AppContext} ctx
 * @param {(b: FrameBundle, signal: AbortSignal) => void} onLoad
 * @param {{tensors?: boolean, keys?: (s: AppState) => any[], run?: (s: AppState) => string | null,
 *          onState?: (state: 'loading' | 'ready' | 'error' | 'empty', err?: any) => void, debounceMs?: number,
 *          reportsRender?: boolean}} [opts]  reportsRender: the tab emits 'frame-rendered' itself (else after onLoad)
 */
export function watchFrame(ctx, onLoad, opts = {}) {
  /** @type {AbortController | null} */
  let ctl = null;
  let disposed = false;
  /** @param {AppState} s */
  const keyOf = (s) => [s.run, s.seq, s.frame, s.filters.scoreThr, s.filters.distThr, ...(opts.keys ? opts.keys(s) : [])];
  const run = async () => {
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    opts.onState && opts.onState('loading');
    try {
      const s = ctx.store.getState();
      const b = await ctx.data.current({ signal, tensors: opts.tensors !== false, run: opts.run ? opts.run(s) : undefined });
      if (signal.aborted || disposed) return;
      if (!b) {
        opts.onState && opts.onState('empty');
        return;
      }
      opts.onState && opts.onState('ready');
      onLoad(b, signal);
      // play mode (core/playback.js) steps once the shown tab has the frame; tabs that draw asynchronously
      // (Sensor Player: point clouds, camera images) pass reportsRender and emit 'frame-rendered' themselves
      if (!opts.reportsRender) ctx.bus.emit('frame-rendered', { tab: ctx.store.getState().tab, run: b.run, seq: b.seq, index: b.index });
    } catch (err) {
      if (isAbortError(err) || disposed) return;
      console.error(err);
      opts.onState && opts.onState('error', err);
    }
  };
  const load = debounce(run, opts.debounceMs ?? 20);
  const unsub = ctx.store.subscribe(() => load(), keyOf);
  run();
  return {
    dispose() {
      disposed = true;
      unsub();
      load.cancel();
      if (ctl) ctl.abort();
    },
    reload: () => run(),
  };
}

export const EVIDENCE_COMMAND = 'py -3.13 -I -B backend\\gtdebug_backend\\evidence\\__main__.py materialize --runs <run ids> --dataset-version <id>';

/**
 * An empty page that leads on: what is missing, what it is, and the button to the page that makes it. No command line in user mode.
 * @param {AppContext} ctx @param {'capture' | 'playback' | 'second-capture' | 'evidence'} what
 */
export function nextEmpty(ctx, what) {
  const go = (/** @type {string} */ text, /** @type {() => void} */ fn, primary = true) => h('button', { class: `btn${primary ? ' btn-primary' : ''}`, type: 'button', onclick: fn }, text);
  const evaluate = () => go('Evaluate a checkpoint', () => openCommand(ctx, 'eval_capture'));
  const [title, hint, extra] = {
    capture: ['No capture yet', 'A capture is a deep recording of one model on a few sequences.', [evaluate()]],
    playback: ['Nothing to play yet', 'Set the folder of the original data, or build scene facts.',
      [go('Set the folders', () => openPaths(ctx)), go('Build scene facts', () => openCommand(ctx, 'scene_facts'), false)]],
    'second-capture': ['Choose a second capture', 'Compare shows two captures on the same frame.', [evaluate()]],
    evidence: ['No evidence dataset yet', 'It is made from captures.',
      developerMode() ? [h('details', { class: 'next-empty-cli' }, h('summary', null, 'Terminal command'), h('code', null, EVIDENCE_COMMAND))] : []],
  }[what];
  const el = empty(/** @type {string} */ (title), /** @type {string} */ (hint));
  if (/** @type {any[]} */ (extra).length) el.append(h('div', { class: 'next-empty-actions' }, extra));
  return el;
}

/**
 * Overlay element that renders loading / empty / error states over a tab body while keeping
 * stale content visible during quick frame changes.
 * @param {HTMLElement} host positioned container
 * @param {() => void} [retry]
 * @param {() => HTMLElement} [emptyNode] what is shown when there is no run or sequence; the tabs pass nextEmpty
 */
export function stateOverlay(host, retry, emptyNode = () => empty('No run / sequence selected', 'Pick a run at the top.')) {
  const el = h('div', { class: 'overlay', hidden: true });
  host.appendChild(el);
  /** @type {any} */ let timer = null;
  let hasContent = false;
  return {
    /** @param {'loading' | 'ready' | 'error' | 'empty'} st @param {any} [err] */
    set(st, err) {
      if (timer) clearTimeout(timer);
      timer = null;
      host.classList.toggle('is-stale', st === 'loading' && hasContent);
      if (st === 'ready') {
        hasContent = true;
        el.hidden = true;
        clear(el);
        return;
      }
      if (st === 'loading') {
        if (hasContent) return; // keep stale content; subtle class only
        timer = setTimeout(() => {
          clear(el);
          el.append(loading());
          el.hidden = false;
        }, 120);
        return;
      }
      hasContent = false;
      clear(el);
      el.append(st === 'empty' ? emptyNode() : errorBox(err, retry));
      el.hidden = false;
    },
  };
}

/**
 * Apply a pick from any view (BEV, camera, table) with linked selection.
 * @param {AppContext} ctx
 * @param {FrameBundle | null} b
 * @param {{type: string, id: number} | null} pick
 */
export function applyPick(ctx, b, pick) {
  if (!pick) {
    ctx.store.clearSelection();
    return;
  }
  if (!b) return;
  /** @type {any} */
  let patch = null;
  if (pick.type === 'det') patch = linkFromDetection(b.frame, pick.id);
  else if (pick.type === 'gt') patch = linkFromGt(b.frame, pick.id);
  else if (pick.type === 'query') patch = linkFromQuery(b.frame, pick.id, b.tensors);
  else if (pick.type === 'track') patch = linkFromTrack(b.frame, pick.id);
  if (patch) ctx.store.set(patch);
}

/**
 * Filter toolbar (classes, statuses, min score, slot type, search). Writes to store.filters.
 * @param {AppContext} ctx
 * @param {string[]} classes
 * @param {{search?: boolean, slotType?: boolean, statuses?: boolean}} [o]
 */
export function filterBar(ctx, classes, o = {}) {
  const root = h('div', { class: 'filterbar', role: 'toolbar', 'aria-label': 'Filters' });
  let cls = classes;
  /** @type {import('../core/profile.js').Profile | null} */
  let profile = null;
  const render = () => {
    clear(root);
    const f = ctx.store.getState().filters;
    const pal = palette();
    const classes = cls;
    const clsSet = new Set((f.classes ?? classes.map((_, i) => i)).map(String));
    root.append(
      h('span', { class: 'fb-label' }, 'Class'),
      chips(classes.map((c, i) => ({ value: String(i), label: c, color: classColor(i, pal) })), clsSet, (next) => {
        const arr = Array.from(next).map(Number).sort((a, b) => a - b);
        ctx.store.setFilters({ classes: arr.length === classes.length ? null : arr });
      }, 'Classes'),
    );
    if (o.statuses !== false) {
      const all = Array.from(new Set([...DET_STATUSES, ...GT_STATUSES]));
      root.append(h('span', { class: 'fb-label' }, 'Status'),
        chips(all.map((s) => ({ value: s, label: s, color: statusColor(s, pal) })), new Set(f.statuses), (next) => ctx.store.setFilters({ statuses: Array.from(next) }), 'Statuses'));
    }
    const minInput = /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: '0', max: '1', step: '0.01', value: String(f.minScore), class: 'range', 'aria-label': 'Minimum display score' }));
    const minVal = h('span', { class: 'mono fb-val' }, fmt(f.minScore));
    minInput.addEventListener('input', () => { minVal.textContent = fmt(Number(minInput.value)); });
    minInput.addEventListener('change', () => ctx.store.setFilters({ minScore: Number(minInput.value) }));
    root.append(h('label', { class: 'field', title: 'Display-only score floor (analysis threshold is in the top bar)' }, h('span', { class: 'fb-label' }, 'Min score'), minInput, minVal));
    if (o.slotType !== false) {
      root.append(h('span', { class: 'fb-label' }, 'Slot'),
        segmented(slotTypeOptions(profile), f.slotType, (v) => ctx.store.setFilters({ slotType: /** @type {any} */ (v) }), 'Slot type'));
    }
    root.append(
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'GT'), h('input', { type: 'checkbox', checked: f.showGt, onchange: (/** @type {Event} */ e) => ctx.store.setFilters({ showGt: /** @type {HTMLInputElement} */ (e.target).checked }) })),
      h('label', { class: 'field' }, h('span', { class: 'fb-label' }, 'Det'), h('input', { type: 'checkbox', checked: f.showDet, onchange: (/** @type {Event} */ e) => ctx.store.setFilters({ showDet: /** @type {HTMLInputElement} */ (e.target).checked }) })),
    );
    if (o.search !== false) {
      const inp = /** @type {HTMLInputElement} */ (h('input', {
        type: 'search', class: 'input', value: f.search, 'data-search': '1', placeholder: 'search: cls:car score>0.5 hyp:dup status:fp … (/)',
        'aria-label': 'Search detections', style: 'min-width:260px',
      }));
      const apply = debounce(() => ctx.store.setFilters({ search: inp.value }), 250);
      inp.addEventListener('input', apply);
      inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') apply.flush(); });
      root.append(inp);
    }
  };
  render();
  const unsub = ctx.store.subscribe(() => {
    // Do not re-render while the user is typing in the search box.
    if (root.contains(document.activeElement) && /** @type {HTMLElement} */ (document.activeElement).tagName === 'INPUT' && /** @type {HTMLInputElement} */ (document.activeElement).type === 'search') return;
    render();
  }, (s) => [s.filters.classes, s.filters.statuses, s.filters.minScore, s.filters.slotType, s.filters.showGt, s.filters.showDet, s.filters.search]);
  return {
    root,
    dispose: unsub,
    /** @param {string[]} next */
    setClasses(next) {
      if (next.join('|') === cls.join('|')) return;
      cls = next;
      render();
    },
    /** Slot-type options follow the run's slot groups. @param {import('../core/profile.js').Profile} p */
    setProfile(p) {
      const sig = (/** @type {any} */ x) => (x ? x.slotGroups.map((/** @type {any} */ g) => g.kind).join('|') : '');
      if (profile && sig(p) === sig(profile)) return;
      profile = p;
      render();
    },
  };
}

/** @param {AppState} s @param {number} det @param {string} code */
export function verdictKey(s, det, code) {
  return `${s.run}/${s.seq}/${s.frame}/${det}/${code}`;
}

/**
 * @param {AppContext} ctx @param {number} det @param {string} code @param {string} v
 */
export function setVerdict(ctx, det, code, v) {
  const s = ctx.store.getState();
  const key = verdictKey(s, det, code);
  const verdicts = { ...s.session.verdicts };
  if (verdicts[key] === v) delete verdicts[key];
  else verdicts[key] = /** @type {any} */ (v);
  ctx.store.setSession({ verdicts });
}

/** @param {string} status */
export function statusBadge(status) {
  return badge(status, (status || 'neutral').toLowerCase(), status);
}

/**
 * Badge for a query slot, labelled with its slot group (from the profile).
 * @param {number | null | undefined} slot
 * @param {import('../core/profile.js').Profile} profile
 */
export function slotBadge(slot, profile) {
  if (slot === null || slot === undefined) return badge('no slot', 'neutral');
  const g = groupOfSlot(profile, slot);
  if (!g) return badge(`slot #${slot}`, 'other', 'Slot outside the manifest slot groups');
  return slotKindBadge(g.kind, `${g.id} #${slot}`, `${g.label} slot ${slot - g.start} of ${g.id} ${groupRangeText(g)}`);
}

/**
 * Explanatory empty state for a tab whose capability is missing (see core/profile.js tabGate).
 * @param {string} title @param {string | null} reason
 */
export function gatedState(title, reason) {
  return h('div', { class: 'tab-scroll' }, empty(title, reason || undefined));
}

/**
 * Section header with an optional observation/correlation/hypothesis tag (design doc section 1).
 * @param {string} text @param {'observation' | 'correlation' | 'hypothesis'} [kind]
 */
export function sectionTitle(text, kind) {
  return h('div', { class: 'section-title' }, text, kind ? h('span', { class: `kind kind-${kind}` }, kind) : null);
}

/**
 * Two-pane split with a resizable left side (CSS var).
 * @param {HTMLElement} left @param {HTMLElement} right @param {string} [cls]
 */
export function split(left, right, cls = '') {
  return h('div', { class: `split ${cls}` }, left, right);
}
