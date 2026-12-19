// @ts-check
/**
 * Review view of the AEB tab (backend ext/aeb_review.py, ADR 0007 addendum): the events of every night and batch from the local
 * SQLite review store, filtered by facets, sortable, paged, with a thumbnail per row. A click on a row plays its short clip in a
 * side panel (the self-contained clip.html in a sandboxed iframe: no access to the workbench); verdict (real / false / unsure) and
 * note are saved to the store at once. Keyboard: down / j and up / k step through the FILTERED table across pages, r f u c set the
 * verdict. Charts are small: false activations per hour per night and the cause breakdown. The simulator is a SURROGATE.
 *
 * Loaded lazily by aeb.js (dynamic import), so a failure here cannot break the other AEB views. DOM nodes only, no HTML strings.
 * Pure logic: aeb_review_logic.js.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { card, empty, errorBox, loading, badge, kv, selectEl, toast } from '../../components/ui.js';
import {
  API, CLIP_SANDBOX, COLUMNS, FACET_LABELS, FACET_ORDER, PAGE_SIZE, VERDICTS, causeBars, exportName, facetOptions, fmt, initialState, nightBars,
  nightsPath, pageOf, profileChoice, queryString, rowView, sortBy, stepKey, toggleFacet, verdictForKey, verdictKind,
} from './aeb_review_logic.js';

/** Small client of /api/x/aeb_review. */
class ReviewApi {
  /** @param {string} base @param {typeof fetch} [f] */
  constructor(base, f) {
    this.base = (base || '').replace(/\/+$/, '');
    this.fetch = f || ((/** @type {any} */ u, /** @type {any} */ o) => fetch(u, o));
  }

  /** @param {string} path */
  url(path) { return `${this.base}/${API}${path}`; }

  /** @param {string} method @param {string} path @param {any} [body] @param {AbortSignal} [signal] */
  async req(method, path, body, signal) {
    const res = await this.fetch(this.url(path), {
      method, signal, headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined, body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await res.text();
    /** @type {any} */ let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    if (!res.ok) throw Object.assign(new Error(data && data.error ? data.error.message : `${res.status} ${res.statusText}`), { status: res.status });
    return data;
  }
}

/** @param {HTMLElement} host @param {import('../registry.js').AppContext} ctx @param {any} ts tab state */
export function mountReview(host, ctx, ts) {
  const api = new ReviewApi(ctx.client.base || '');
  ts.review = ts.review || initialState();
  /** @type {import('./aeb_review_logic.js').ReviewState} */
  let st = ts.review;
  /** @type {any[]} */ let rows = [];
  let total = 0;
  /** @type {string[]} */ let keys = [];
  /** @type {any} */ let facets = null;
  /** @type {any} */ let nights = null;
  let nightProfile = '';          // profile of the per-night chart ('' = the latest ingest)
  /** @type {string | null} */ let sel = ts.reviewSel || null;
  /** @type {AbortController | null} */ let ctl = null;
  let gen = 0;
  let disposed = false;

  const filterBar = h('div', { class: 'aeb-rv-filters' });
  const chartBar = h('div', { class: 'aeb-grid' });
  const tableHost = h('div', { class: 'aeb-rv-table' });
  const panel = h('div', { class: 'aeb-rv-panel' });
  host.append(chartBar, filterBar, h('div', { class: 'aeb-rv-split' }, tableHost, panel));

  const setState = (/** @type {any} */ next) => { st = next; ts.review = st; load(); };

  // ------------------------------------------------------------------ data
  async function load(keepPanel = false) {
    const my = ++gen;
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const signal = ctl.signal;
    if (!rows.length) { clear(tableHost); tableHost.append(loading('Loading events')); }
    try {
      const f = queryString(st);
      const [ev, fa, ky, ni] = await Promise.all([api.req('GET', `events?${queryString(st, { paging: true })}`, undefined, signal),
        api.req('GET', `facets?${f}`, undefined, signal), api.req('GET', `keys?${f}`, undefined, signal), api.req('GET', nightsPath(nightProfile), undefined, signal)]);
      if (my !== gen) return;
      rows = ev.rows || []; total = ev.total || 0; facets = fa; keys = ky.keys || []; nights = ni;
      if (!ev.store) { drawEmpty(); return; }
      if (sel && !keys.includes(sel)) sel = null;
      drawCharts(); drawFilters(); drawTable();
      if (!keepPanel) drawPanel();
    } catch (e) {
      if (my !== gen || isAbortError(e) || disposed) return;
      clear(tableHost); tableHost.append(errorBox(e, () => load()));
    }
  }

  function drawEmpty() {
    clear(chartBar); clear(filterBar); clear(panel);
    clear(tableHost);
    tableHost.append(empty('No review store yet', 'Run commands/58_aeb_overnight.sh (or tools/aeb/aeb_report.py --review) first: it writes artifacts/aeb/review.sqlite with the events and their clips.'));
  }

  // ------------------------------------------------------------------ charts and filters
  function drawCharts() {
    clear(chartBar);
    const nb = nightBars((nights && nights.nights) || []);
    const pc = profileChoice((nights && nights.profiles) || [], (nights && nights.nights) || [], nightProfile);
    const picker = pc.options.length > 1 ? selectEl(pc.options, pc.used, (/** @type {string} */ v) => { nightProfile = v; load(true); }, { 'aria-label': 'Profile of the per-night rates' }) : null;
    chartBar.append(card('False activations per hour, per night', [picker, nb.length ? h('div', { class: 'aeb-bars' }, nb.map((b) => h('div', { class: 'aeb-bar', title: b.title },
      h('span', { class: 'aeb-bar-key' }, b.label), h('span', { class: 'aeb-bar-track' }, h('span', { class: 'aeb-bar-fill', style: `width:${Math.round(b.share * 100)}%` })),
      h('span', { class: 'aeb-bar-n' }, b.text)))) : empty('No known-negative recording yet', 'Hours of recordings with expectation none give the rate.')],
    { kind: 'observation', subtitle: `known-negative recordings only; profile ${pc.label || 'none'}` }));
    const cb = causeBars((facets && facets.causes) || []);
    chartBar.append(card('Causes (filtered)', cb.length ? h('div', { class: 'aeb-bars' }, cb.map((b) => h('div', { class: 'aeb-bar' }, h('span', { class: 'aeb-bar-key' }, b.label),
      h('span', { class: 'aeb-bar-track' }, h('span', { class: 'aeb-bar-fill', style: `width:${Math.round(b.share * 100)}%` })), h('span', { class: 'aeb-bar-n' }, String(b.n))))) :
      empty('Nothing to break down'), { kind: 'observation', subtitle: 'MI hint, else triage' }));
  }

  function drawFilters() {
    clear(filterBar);
    const q = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm', placeholder: 'search run / recording / note / target', value: st.q, 'aria-label': 'Search events' }));
    q.addEventListener('change', () => setState({ ...st, q: q.value.trim(), page: 0 }));
    const num = (/** @type {string} */ key, /** @type {string} */ label) => {
      const i = /** @type {HTMLInputElement} */ (h('input', { class: 'input input-sm aeb-rv-num', placeholder: label, value: st.ranges[key] || '', 'aria-label': label, inputmode: 'decimal' }));
      i.addEventListener('change', () => setState({ ...st, ranges: { ...st.ranges, [key]: i.value.trim() }, page: 0 }));
      return i;
    };
    filterBar.append(h('div', { class: 'row' }, q, num('ttc_s__max', 'TTC <= s'), num('target_range_m__max', 'range <= m'), num('ego_speed_m_s__min', 'ego v >= m/s'),
      h('button', { class: 'btn btn-sm', onclick: () => setState(initialState()) }, 'Reset filters'),
      h('a', { class: 'btn btn-sm', href: api.url(`export?${queryString(st)}`), download: exportName(st), title: 'all rows of the filtered table, not just this page' }, 'Export CSV')));
    for (const f of FACET_ORDER) {
      const opts = facetOptions(f, (facets && facets.facets && facets.facets[f]) || [], st.facets[f] || []);
      if (opts.length < 2 && !opts.some((o) => o.on)) continue;
      filterBar.append(h('div', { class: 'aeb-rv-facet', role: 'group', 'aria-label': FACET_LABELS[f] || f }, h('span', { class: 'aeb-rv-facet-name' }, `${FACET_LABELS[f] || f}:`),
        opts.slice(0, 14).map((o) => h('button', { class: `chip ${o.on ? 'on' : ''}`, 'aria-pressed': o.on ? 'true' : 'false', onclick: () => setState(toggleFacet(st, f, o.value)) }, `${o.label} (${o.n})`))));
    }
  }

  // ------------------------------------------------------------------ table
  function drawTable() {
    clear(tableHost);
    if (!rows.length) { tableHost.append(empty('No event matches', 'Loosen the filters.')); return; }
    const head = h('tr', null, COLUMNS.map((c) => h('th', { class: c.sort ? 'sortable' : '', 'aria-sort': st.sort === c.sort ? (st.desc ? 'descending' : 'ascending') : null,
      onclick: c.sort ? () => setState(sortBy(st, c.sort)) : null }, c.label + (st.sort === c.sort ? (st.desc ? ' v' : ' ^') : ''))));
    const body = rows.map((r) => {
      const v = rowView(r, api.base);
      const tr = h('tr', { class: `aeb-rv-row ${r.ukey === sel ? 'sel' : ''}`, tabindex: '0', 'aria-selected': r.ukey === sel ? 'true' : 'false', onclick: () => select(r.ukey) },
        h('td', null, v.thumb ? h('img', { class: 'aeb-rv-thumb', src: v.thumb, alt: '', loading: 'lazy', width: '96' }) : h('span', { class: 'hint' }, v.clip ? '' : 'no clip')),
        h('td', null, v.night), h('td', null, v.recording), h('td', null, v.t), h('td', null, badge(v.stage, v.stage === 'full' ? 'fp' : v.stage === 'partial' ? 'warn' : 'info')),
        h('td', null, v.ego), h('td', null, v.target), h('td', null, v.range), h('td', null, v.closing), h('td', null, v.ttc), h('td', null, v.triage),
        h('td', null, v.suppressor), h('td', null, v.verdict ? badge(v.verdict, verdictKind(v.verdict)) : h('span', { class: 'hint' }, '-')));
      tr.addEventListener('keydown', (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') select(r.ukey); });
      return tr;
    });
    const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    tableHost.append(h('table', { class: 'tbl aeb-rv-tbl' }, h('thead', null, head), h('tbody', null, body)),
      h('div', { class: 'row aeb-rv-pager' }, h('button', { class: 'btn btn-sm', disabled: st.page <= 0, onclick: () => setState({ ...st, page: st.page - 1 }) }, 'Previous page'),
        h('span', { class: 'hint' }, `page ${st.page + 1} of ${pages}, ${total} event(s)`),
        h('button', { class: 'btn btn-sm', disabled: st.page + 1 >= pages, onclick: () => setState({ ...st, page: st.page + 1 }) }, 'Next page')));
  }

  /** @param {string | null} key */
  function select(key) {
    sel = key; ts.reviewSel = key;
    const i = key ? keys.indexOf(key) : -1;
    if (i >= 0 && pageOf(i) !== st.page) { st = { ...st, page: pageOf(i) }; ts.review = st; load(); return; }
    drawTable(); drawPanel();
  }

  // ------------------------------------------------------------------ side panel: clip, properties, verdict
  function drawPanel() {
    clear(panel);
    const r = rows.find((x) => x.ukey === sel);
    if (!r) { panel.append(empty('Select an event', 'Click a row (or press j / k) to play its clip.')); return; }
    const v = rowView(r, api.base);
    const i = keys.indexOf(r.ukey);
    const note = /** @type {HTMLInputElement} */ (h('input', { class: 'input aeb-rv-note', placeholder: 'note (saved on Enter / leaving the field)', value: v.note, maxlength: '2000', 'aria-label': 'Review note' }));
    note.addEventListener('change', () => save(r.ukey, undefined, note.value));
    panel.append(card(`${r.recording || r.run}  ${r.event_id}`, [
      v.clip ? clipFrame(v.clip) : empty('No clip for this event', 'The clip could not be built (see the ingest log) or the run has no camera image.'),
      h('div', { class: 'row aeb-rv-nav' }, h('button', { class: 'btn btn-sm', onclick: () => select(stepKey(keys, sel, -1)) }, 'Previous (k)'),
        h('span', { class: 'hint' }, `${i + 1} / ${keys.length} in the filtered table`), h('button', { class: 'btn btn-sm', onclick: () => select(stepKey(keys, sel, 1)) }, 'Next (j)'),
        v.clip ? h('a', { class: 'btn btn-sm', href: v.clip, target: '_blank', rel: 'noopener' }, 'Open clip in a tab') : null,
        v.link ? h('a', { class: 'btn btn-sm', href: v.link }, 'Open in the workbench') : null),
      kv([['stage / TTC', `${r.stage || '-'} / ${fmt(r.ttc_s, 2)} s`], ['ego', `${fmt(r.ego_speed_m_s, 1)} m/s, ax ${fmt(r.ego_ax_m_s2, 2)} m/s2, yaw rate ${fmt(r.ego_yaw_rate_rad_s, 3)} rad/s`],
        ['target', `${r.target_class || '-'} (score ${fmt(r.target_score, 2)}), ${fmt(r.target_range_m, 1)} m, closing ${fmt(r.target_rel_speed_m_s, 1)} m/s`],
        ['triage', `${r.triage || '-'}  suppressor ${r.suppressor || '-'}  MI hint ${r.mi_hint || '-'}`], ['expectation', r.expectation || '-'],
        ['profile', `${r.profile} ${r.profile_key8}`], ['reviewed', r.reviewed_at || 'not yet']]),
      h('div', { class: 'row aeb-rv-verdicts', role: 'group', 'aria-label': 'Verdict' }, VERDICTS.map((x) => h('button', {
        class: `btn btn-sm ${x.value && x.value === r.verdict ? 'btn-primary' : ''}`, title: x.help, 'aria-pressed': x.value && x.value === r.verdict ? 'true' : 'false',
        onclick: () => save(r.ukey, x.value, undefined) }, `${x.label} (${x.key})`))),
      note,
    ], { kind: 'action', subtitle: 'surrogate AEB, not the production AEB' }));
  }

  /** The clip page is fetched and shown as srcdoc in a sandboxed frame (opaque origin: scripts run, no access to the workbench or its API). @param {string} url */
  function clipFrame(url) {
    const frame = h('iframe', { class: 'aeb-rv-clip', sandbox: CLIP_SANDBOX, title: 'AEB clip', referrerpolicy: 'no-referrer' });
    const my = sel;
    fetch(url).then((r) => (r.ok ? r.text() : Promise.reject(new Error(`${r.status} ${r.statusText}`)))).then((html) => {
      if (!disposed && my === sel) /** @type {HTMLIFrameElement} */ (frame).srcdoc = html;
    }).catch((e) => { if (!disposed) toast(`Clip not loaded: ${e.message}`, 'error'); });
    return frame;
  }

  /** @param {string} key @param {string} [verdict] @param {string} [text] */
  async function save(key, verdict, text) {
    try {
      const out = await api.req('POST', 'verdict', { key, ...(verdict !== undefined ? { verdict } : {}), ...(text !== undefined ? { note: text } : {}) });
      const i = rows.findIndex((x) => x.ukey === key);
      if (i >= 0) rows[i] = out.row;
      drawTable(); drawPanel();
      if (verdict !== undefined && st.facets.verdict) load(true);       // the verdict filter may now drop the row: the table follows
    } catch (e) { toast(`Could not save: ${/** @type {any} */ (e).message}`, 'error'); }
  }

  // ------------------------------------------------------------------ keyboard
  /** @param {KeyboardEvent} e */
  const onKey = (e) => {
    if (disposed || !host.isConnected || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = /** @type {HTMLElement} */ (e.target);
    const typing = !!t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT');
    if (typing) return;
    if (e.key === 'ArrowDown' || e.key === 'j') { e.preventDefault(); select(stepKey(keys, sel, 1)); return; }
    if (e.key === 'ArrowUp' || e.key === 'k') { e.preventDefault(); select(stepKey(keys, sel, -1)); return; }
    const v = verdictForKey(e.key, typing);
    if (v !== null && sel) { e.preventDefault(); save(sel, v, undefined); }
  };
  document.addEventListener('keydown', onKey);
  load();

  return {
    destroy() {
      disposed = true;
      if (ctl) ctl.abort();
      document.removeEventListener('keydown', onKey);
      clear(host);
    },
  };
}
