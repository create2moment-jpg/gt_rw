// @ts-check
/**
 * The weak spot finder: "these situations cost the most", the first view of the metrics (Query & Cohorts, data source sensor state).
 * Asking is here (one answer on screen, a newer request drops an older one), the shaping is metrics_weak_logic.js. A row opens its condition in
 * the metrics view, with the list of its objects and the player.
 */
import { h, clear, isAbortError } from '../../core/util.js';
import { segmented } from '../../components/ui.js';
import { PALETTE, UNKNOWN_COLOR } from './sensor_state_model.js';
import { refusal, count, runLabel } from './metrics_logic.js';
import { chooseRun } from './metrics_many_logic.js';
import { theme } from './metrics_charts.js';
import { causeLine } from './metrics_why_logic.js';
import { chip, selectionLine } from './sets_ui.js';
import { barShare, changeText, clickStep, messagesOf, costScale, costText, detailText, mark, noRowsText, requestOf, summaryText, tabsOf, whyLine, whyOf } from './metrics_weak_logic.js';

const ID = 'metrics-weak-style';
const CSS = `
.mx-main[hidden] { display: none; }
.wk-head { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; }
.wk-head h3 { margin: 0; font-size: var(--fs-md); font-weight: 650; } .wk-head .grow { flex: 1; }
.wk-sum { color: var(--text-dim); font-size: var(--fs-sm); margin: 6px 0 10px; }
.wk-note { font-size: var(--fs-sm); margin: 0 0 8px; padding: 6px 10px; border-left: 3px solid var(--text-dim); background: var(--fill); border-radius: var(--radius-sm); }
.wk-list { list-style: none; margin: 0; padding: 0; display: grid; }
.wk-row { display: grid; grid-template-columns: 26px minmax(0, 1fr) 230px 112px; gap: 4px 14px; align-items: center; padding: 8px 6px; border-top: 0.5px solid var(--border); cursor: pointer; border-radius: var(--radius-sm); }
.wk-row:first-child { border-top: 0; } .wk-row:hover { background: var(--fill); } .wk-row:focus-visible { outline: 3px solid var(--ring); outline-offset: -3px; }
.wk-colhead { cursor: default; color: var(--text-dim); font-size: var(--fs-xs); font-weight: 600; padding-top: 2px; padding-bottom: 2px; } .wk-colhead:hover { background: none; }
.wk-rank { color: var(--text-dim); font-variant-numeric: tabular-nums; text-align: right; }
.wk-title { font-weight: 600; font-size: var(--fs-md); } .wk-title .wk-mark { margin-left: 8px; }
.wk-sub { color: var(--text-dim); font-size: var(--fs-xs); line-height: 1.45; margin-top: 2px; }
.wk-mark { display: inline-block; font-size: var(--fs-xs); font-weight: 600; padding: 0 7px; border-radius: 9px; border: 1px solid var(--text-dim); white-space: nowrap; }
.wk-mark.no { border-style: dashed; font-weight: 400; color: var(--text-dim); } .wk-mark.hint { border-style: dotted; font-weight: 400; color: var(--text-dim); }
.wk-cost { display: grid; gap: 3px; } .wk-bar { height: 8px; border-radius: 4px; background: var(--fill-hover); overflow: hidden; } .wk-bar i { display: block; height: 100%; background: var(--text); border-radius: 4px; }
.wk-bar.faint i { background: var(--text-dim); opacity: .6; } .wk-cost b { font-variant-numeric: tabular-nums; font-size: var(--fs-sm); } .wk-cost small { color: var(--text-dim); font-size: var(--fs-xs); }
.wk-why { display: flex; gap: 2px; height: 12px; } .wk-why i { background: var(--c); min-width: 3px; border-radius: 2px; }
.wk-ex { grid-column: 2 / -1; font-size: var(--fs-xs); color: var(--text-dim); display: flex; flex-wrap: wrap; gap: 4px 12px; }
.wk-ex button { all: unset; cursor: pointer; color: var(--accent); } .wk-ex button:hover { text-decoration: underline; } .wk-ex button:focus-visible { outline: 3px solid var(--ring); }
.wk-split { padding: 10px 6px 4px; border-top: 0.5px solid var(--border-strong); color: var(--text-dim); font-size: var(--fs-xs); }
.wk-more { grid-column: 2 / -1; } .wk-legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: var(--fs-xs); color: var(--text-dim); margin-top: 10px; } .wk-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; background: var(--c); margin-right: 5px; vertical-align: -1px; }
.wk-tbl { width: 100%; border-collapse: collapse; font-size: var(--fs-sm); font-variant-numeric: tabular-nums; } .wk-tbl td, .wk-tbl th { padding: 5px 8px; border-top: 0.5px solid var(--border); text-align: left; }
.wk-tbl th { font-size: var(--fs-xs); color: var(--text-dim); font-weight: 600; } .wk-tbl tr.go { cursor: pointer; } .wk-tbl tr.go:hover td { background: var(--fill); }
.wk-word { font-weight: 650; } .wk-word.better::before { content: '▼ '; } .wk-word.worse::before { content: '▲ '; } .wk-word.flat { font-weight: 400; color: var(--text-dim); } .wk-word.flat::before { content: '= '; }
@container (max-width: 960px) { .wk-row { grid-template-columns: 22px minmax(0, 1fr) 160px; } .wk-row .wk-why { display: none; } }
`;

/**
 * @param {{api: any, st: any, setField?: () => any[], sets: () => any[], life: AbortSignal, me: string, kindField?: (changed: () => void) => HTMLElement | null, openQuery: (step: {text: string, list: string, run: string}) => void, openPlayer: (row: any, what: string) => void, restart: () => void, match?: (what: any) => void}} o
 */
export function createWeakPanel(o) {
  if (!document.getElementById(ID)) document.head.appendChild(h('style', { id: ID }, CSS));
  const { st, api } = o;
  const el = h('div', { class: 'mx-main' });
  /** @type {any} */ let doc = null;
  /** @type {any} */ let failed = null;
  let busy = false, seq = 0, asked = '', tab = '';
  /** @type {AbortController | null} */ let ctl = null;
  const open = new Set();

  const key = () => JSON.stringify([st.a, st.b, st.score, st.distance, st.kind, st.set]);

  async function load(force = false) {
    if (!force && doc && asked === key()) { draw(); return; }
    const my = ++seq;
    if (ctl) ctl.abort();
    ctl = new AbortController();
    busy = true;
    failed = null;
    asked = key();
    draw();
    try {
      const got = await api.post('metrics/weakspots', requestOf(st, 10, o.me), ctl.signal);
      if (my !== seq) return;
      doc = got.answer;
    } catch (err) {
      if (my !== seq || isAbortError(err)) return;
      if (/** @type {any} */ (err).code !== 'cancelled') failed = refusal(/** @type {any} */ (err), '');
      doc = null;
    }
    busy = false;
    draw();
  }

  function stop() {
    seq++;
    if (ctl) ctl.abort();
    api.post('metrics/cancel', { client: o.me }).catch(() => {});
    busy = false;
  }

  function picker(/** @type {'a' | 'b'} */ k, /** @type {string} */ label) {
    const sets = o.sets();
    const s = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': label, onchange: () => { chooseRun(st, k, s.value); load(true); } },
      k === 'b' ? h('option', { value: '' }, 'no comparison') : null, sets.filter((m) => k === 'a' || m.match_set_id !== st.a).map((m) => h('option', { value: m.match_set_id }, runLabel(m, sets)))));
    s.value = st[k];
    return h('label', { class: 'mx-field' }, label, s);
  }

  function draw() {
    clear(el);
    const head = h('div', { class: 'wk-head' }, h('h3', null, 'Weak spots'), h('span', { class: 'grow' }), ...(o.setField ? o.setField() : []), o.kindField ? o.kindField(() => load()) : null, picker('a', st.b ? 'Run A' : 'Run'), picker('b', 'compare with'),
      h('button', { class: 'btn', type: 'button', onclick: () => load(true) }, busy ? 'Calculating …' : 'Calculate again'), busy ? h('button', { class: 'btn', type: 'button', onclick: () => { stop(); draw(); } }, 'Stop') : null);
    const card = h('section', { class: 'mx-card' }, head);
    el.append(card);
    if (failed) { card.append(h('div', { class: 'mx-note', role: 'alert' }, h('p', null, failed.message), h('div', { class: 'mx-row' }, failed.steps.slice(0, 2).map((/** @type {any} */ s, /** @type {number} */ i) => h('button', { class: `btn${i ? '' : ' btn-primary'}`, type: 'button', onclick: () => { if (s.do === 'match' && o.match) o.match(s.value); else load(true); } }, i || (s.do === 'match' && o.match) ? s.label : 'Try again')))));  return; }
    if (!doc) { card.append(h('p', { class: 'wk-sum', role: 'status' }, busy ? 'Looking for the situations that cost the most … a large store takes a minute.' : 'Nothing calculated yet.')); card.append(h('div', { class: 'mx-prog on' })); return; }
    const tabs = tabsOf(doc);
    if (st.weakTab) { tab = st.weakTab; st.weakTab = ''; }        // another page asked for one list, once (Overview: "Show what got worse")
    if (!tabs.some((t) => t.id === tab)) tab = tabs.length ? tabs[0].id : '';
    const sets = o.sets();
    [st.a, st.b].filter(Boolean).forEach((id, i) => {
      const m = sets.find((x) => x.match_set_id === id);
      if (m && m.who) card.append(h('p', { class: 'mx-identity' }, i ? 'compared with ' : '', m.who));
    });
    card.append(h('p', { class: 'wk-sum' }, summaryText(doc), ' ', chip(doc.sensor_set), ' ', selectionLine(doc.sensor_set)));
    for (const n of (doc.sensor_set && doc.sensor_set.notes) || []) card.append(h('p', { class: 'wk-note', role: 'status' }, n));
    for (const m of messagesOf(doc)) card.append(h('p', { class: 'wk-note', role: m.level === 'warning' ? 'alert' : 'status' }, m.text));
    if (tabs.length > 1) card.append(h('div', { class: 'mx-row', style: 'margin-bottom:6px' }, segmented(tabs.map((t) => ({ value: t.id, label: `${t.label} ${t.n}` })), tab, (v) => { tab = v; draw(); }, 'Which list')));
    card.classList.toggle('mx-old', busy);
    if (tab === 'misses' || tab === 'false') card.append(list(doc[tab].rows, /** @type {'misses' | 'false'} */ (tab)), legend(tab === 'misses'));
    else if (tab === 'changed') card.append(changed(doc.compare.misses.rows));
    else if (tab === 'fixed') card.append(fixed(doc.compare.misses.fixed_broken));
    else card.append(h('p', { class: 'wk-sum' }, 'Nothing to list.'));
  }

  /** @param {any[]} rows @param {'misses' | 'false'} kind */
  function list(rows, kind) {
    if (!rows.length) return h('p', { class: 'wk-sum' }, noRowsText(doc, kind));
    const scale = costScale(rows), th = theme();
    const color = (/** @type {number} */ slot) => `--c:${slot < 0 ? UNKNOWN_COLOR[th] : PALETTE[th][slot]}`;
    const head = h('li', { class: 'wk-row wk-colhead', 'aria-hidden': 'true' }, h('span'), h('span', null, 'Situation'), h('span', null, kind === 'misses' ? 'Cost: misses above similar objects' : 'Cost: false boxes above similar boxes'), h('span', null, kind === 'misses' ? 'Why missed' : ''));
    const firstGuess = rows.findIndex((r) => r.confirmed !== true);
    return h('ol', { class: 'wk-list' }, [head, ...rows.flatMap((r, at) => [at === firstGuess && at > 0 ? h('li', { class: 'wk-split' }, 'Not confirmed: the other half of the recordings does not show these clearly. Treat them as guesses.') : null, (() => {
      const m = mark(r.confirmed), why = kind === 'misses' ? whyOf(r) : [];
      const go = () => o.openQuery(clickStep(r, kind));
      const exOpen = open.has(`${kind}${r.rank}`);
      return h('li', { class: 'wk-row', tabindex: '0', role: 'button', title: `Open ${r.condition} in the metrics view, with its list and the player`, onclick: go,
        onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') go(); } },
      h('span', { class: 'wk-rank' }, String(r.rank)),
      h('div', null, h('div', { class: 'wk-title' }, r.title, h('span', { class: `wk-mark${r.confirmed === false ? ' no' : r.confirmed === null ? ' hint' : ''}`, title: m.title }, `${m.sign} ${m.text}`)),
        h('div', { class: 'wk-sub' }, detailText(r)), kind === 'misses' ? h('div', { class: 'wk-sub' }, `why missed: ${whyLine(r) || 'not known'}`) : null,
        causeLine(r) ? h('div', { class: 'wk-sub wk-causes', title: 'The two largest causes; the finer split is in the metrics view' }, `${kind === 'misses' ? 'largest causes' : 'why false'}: ${causeLine(r)}`) : null),
      h('div', { class: 'wk-cost', title: costText(r) }, h('div', { class: `wk-bar${r.confirmed ? '' : ' faint'}` }, h('i', { style: `width:${Math.round(100 * barShare(r.cost, scale))}%` })), h('b', null, `${r.cost > 0 ? '+' : ''}${Math.round(r.cost)}`)),
      h('div', { class: 'wk-why', title: kind === 'misses' ? why.map((p) => `${p.n} ${p.label}`).join(', ') : '' }, why.map((p) => h('i', { style: `${color(p.slot)};flex:${p.share} 1 0` }))),
      r.also_count ? h('div', { class: 'wk-more wk-sub' }, `${count(r.also_count, 'overlapping situation')} grouped here, for example ${r.also[0]}`) : null,
      h('div', { class: 'wk-ex' }, h('button', { type: 'button', 'aria-expanded': String(exOpen), onclick: (/** @type {Event} */ e) => { e.stopPropagation(); const k = `${kind}${r.rank}`; if (open.has(k)) open.delete(k); else open.add(k); draw(); } }, exOpen ? 'Hide examples' : 'Show examples'),
        ...(exOpen ? r.examples.map((/** @type {any} */ x) => h('button', { type: 'button', title: 'Open in the player', onclick: (/** @type {Event} */ e) => { e.stopPropagation(); o.openPlayer(x, kind); } }, `${x.class} ${x.distance_m ?? '–'} m, frame ${x.frame_index ?? '–'}, recording ${x.recording_key.slice(0, 8)}`)) : [])));
    })()]).filter(Boolean)]);
  }

  /** @param {boolean} withWhy */
  function legend(withWhy) {
    const th = theme();
    return h('div', { class: 'wk-legend' }, h('span', null, 'Bar: how many more than similar objects of the same class and distance. A solid bar is confirmed; a faint one is not.'),
      withWhy ? whyOf({ why: { score: 1, class: 1, position: 1, nothing: 1 } }).map((p) => h('span', null, h('i', { style: `--c:${p.slot < 0 ? UNKNOWN_COLOR[th] : PALETTE[th][p.slot]}` }), p.label)) : null);
  }

  /** @param {any[]} rows */
  function changed(rows) {
    if (!rows.length) return h('p', { class: 'wk-sum' }, 'No situation to compare.');
    return h('table', { class: 'wk-tbl' }, h('thead', null, h('tr', null, h('th', null, 'Change'), h('th', null, 'Situation'), h('th', null, 'Misses A → B'), h('th', null, 'Paired 95 % interval of the change'))),
      h('tbody', null, rows.map((r) => {
        const c = changeText(r), go = () => o.openQuery({ text: r.condition, list: 'misses', run: 'a' });
        return h('tr', { class: 'go', tabindex: '0', title: 'Open in the metrics view', onclick: go, onkeydown: (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Enter') go(); } },
          h('td', null, h('span', { class: `wk-word ${c.what === 'no clear change' ? 'flat' : c.what}` }, c.what)), h('td', null, r.title), h('td', null, c.text), h('td', null, c.interval || '–'));
      })));
  }

  /** @param {any} fb */
  function fixed(fb) {
    const part = (/** @type {string} */ title, /** @type {string} */ hint, /** @type {any} */ x, /** @type {string} */ what) => h('section', null, h('h4', { style: 'margin:10px 0 2px' }, `${title}: ${x.total}`), h('p', { class: 'wk-sub' }, hint),
      h('p', { class: 'wk-sub' }, Object.entries(x.by_class).map(([c, n]) => `${c} ${n}`).join(' · ') || 'none'),
      h('div', { class: 'wk-ex' }, x.rows.slice(0, 12).map((/** @type {any} */ r) => h('button', { type: 'button', onclick: () => o.openPlayer(r, what) }, `${r.class} ${r.distance_m ?? '–'} m, recording ${r.recording_key.slice(0, 8)}`)),
        x.truncated ? h('span', null, `the first ${x.rows.length} of ${x.total}`) : null));
    return h('div', null, part('Fixed', 'Missed by A, found by B.', fb.fixed, 'hits'), part('Broken', 'Found by A, missed by B. Look at these first after a training.', fb.broken, 'misses'));
  }

  return { el, load, stop, unmount() { stop(); } };
}
