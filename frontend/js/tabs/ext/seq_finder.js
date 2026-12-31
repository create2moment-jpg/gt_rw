// @ts-check
/**
 * The sequence finder of the top bar: "Find" beside the sequence opens a panel that builds the question with the user. Type a word ("night", "no rain",
 * "5 pedestrian") and choose what it means, or click a value; every value says how many sequences it leaves. The list below opens a sequence, and
 * while there are conditions the sequence list, ‹ › and 🎲 only offer the matches (shown_model.js `sequencesOf`).
 *
 *     const finder = createSeqFinder(ctx, { sequences, changed });   topbar.append(finder.root);   finder.update() when the run or the sequence changed
 *
 * The logic is seq_finder_logic.js. Nodes and text nodes only, no HTML from data.
 */
import { h } from '../../core/util.js';
import { filterNow, setFilter } from './shown_model.js';
import { add, condWords, facets, find, readConds, remove, rowWords, suggest } from './seq_finder_logic.js';

/** @typedef {import('./seq_finder_logic.js').Cond} Cond */
const PAGE = 100, AGAIN_MS = 1200;

/** @param {import('../registry.js').AppContext} ctx @param {{sequences: () => any[], changed: () => void}} host sequences: what the list would offer without conditions */
export function createSeqFinder(ctx, host) {
  /** @type {import('./seq_finder_logic.js').Data | null} */ let data = null;
  let open = false, note = '', active = 0, shown = PAGE, loading = false;
  /** @type {Cond[]} */ let conds = readConds(filterNow()?.conds);
  /** @type {import('./seq_finder_logic.js').Suggestion[]} */ let offers = [];
  let again = 0;

  const button = h('button', { class: 'btn btn-sm sf-btn', type: 'button', 'aria-haspopup': 'dialog', 'aria-expanded': 'false', title: 'Find a sequence by road, light, weather, speed or objects', onclick: () => (open ? close() : show()) }, 'Find');
  const input = /** @type {HTMLInputElement} */ (h('input', { class: 'input rm-search', type: 'text', autocomplete: 'off', spellcheck: 'false', role: 'combobox', 'aria-expanded': 'false', 'aria-controls': 'sf-offers', 'aria-label': 'Condition',
    placeholder: 'Type: highway, night, no rain, 5 pedestrians, truck, speed under 60', oninput: () => { active = 0; draw(); }, onkeydown: onKey }));
  const offersEl = h('div', { class: 'sf-offers', id: 'sf-offers', role: 'listbox', 'aria-label': 'What the words can mean' });
  const condsEl = h('div', { class: 'sf-conds' }), facetsEl = h('div', { class: 'sf-facets' }), countEl = h('b', { role: 'status' }), listEl = h('div', { class: 'sf-list' });
  const clearBtn = h('button', { class: 'rm-pick', type: 'button', onclick: () => apply([]) }, 'Clear all');
  const body = h('div', { class: 'sf-body' }, condsEl, facetsEl, h('div', { class: 'sf-count' }, countEl, h('span', { class: 'spacer' }), clearBtn), listEl);
  const say = h('p', { class: 'sf-note', role: 'status' });
  const pop = h('div', { class: 'rm-pop sf-pop', role: 'dialog', 'aria-label': 'Find a sequence', hidden: true }, h('div', { class: 'rm-head' }, input), offersEl, say, body);
  const root = h('span', { class: 'sf-root needs-frames' }, button, pop);

  const keyed = () => host.sequences().filter((x) => x.split_sha);
  const keys = () => keyed().map((x) => String(x.split_sha));

  async function load() {
    if (loading) return;
    loading = true;
    clearTimeout(again);
    if (!data) { note = 'Reading what is in the sequences …'; draw(); }
    try {
      const res = await fetch(`${ctx.client.base || ''}/api/x/result_layers/find`), doc = await res.json();
      if (!res.ok) throw new Error(doc?.error?.message || `the workbench answered ${res.status}`);
      if (doc.state === 'reading') again = window.setTimeout(() => { if (open) void load(); }, AGAIN_MS);
      else {
        data = doc;
        note = doc.state === 'none' ? 'The sensor state has no scene facts yet. Run Control > Sensor state builds them.' : doc.state === 'failed' ? 'The scene facts could not be read. The reason is in the log of the workbench.'
          : !keys().some((k) => doc.recordings[k]) ? 'The scene facts do not know the sequences of this run. Choose "Original data" or a night in the run menu.' : '';
        if (!note && conds.length) apply(conds);
      }
    } catch (e) { note = `Not available: ${e instanceof Error ? e.message : String(e)}`; } finally { loading = false; }
    draw();
  }

  /** @param {Cond[]} next */
  function apply(next) {
    conds = next;
    shown = PAGE;
    setFilter(conds.length && data ? { conds, keys: find(data.recordings, conds) } : null);
    host.changed();
    update();
    draw();
  }

  /** @param {import('./seq_finder_logic.js').Suggestion} s */
  function take(s) { input.value = ''; active = 0; apply(add(conds, s.cond)); input.focus(); }

  /** @param {KeyboardEvent} ev */
  function onKey(ev) {
    if ((ev.key === 'ArrowDown' || ev.key === 'ArrowUp') && offers.length) { ev.preventDefault(); active = (active + (ev.key === 'ArrowDown' ? 1 : -1) + offers.length) % offers.length; draw(); }
    else if (ev.key === 'Enter' && offers[active]) { ev.preventDefault(); take(offers[active]); }
    else if (ev.key === 'Backspace' && !input.value && conds.length) { ev.preventDefault(); apply(conds.slice(0, -1)); }
  }

  /** One condition as a line that can be changed. @param {Cond} c */
  function condRow(c) {
    const f = data?.fields.find((x) => x.id === c.field), swap = (/** @type {Partial<Cond>} */ x) => apply(conds.map((y) => (y === c ? /** @type {Cond} */ ({ ...c, ...x }) : y)));
    const tags = c.op === 'is' || c.op === 'not';
    const op = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', 'aria-label': 'Comparison', onchange: () => swap({ op: /** @type {any} */ (op.value) }) },
      (tags ? [['is', 'is'], ['not', 'is not']] : [['min', 'at least'], ['max', 'at most']]).map(([v, t]) => h('option', { value: v }, t))));
    op.value = c.op;
    return h('div', { class: 'sf-cond' }, h('span', { class: 'sf-name' }, f ? f.label : c.field), op,
      tags ? h('span', { class: 'sf-values' }, (c.values || []).map((v) => h('button', { type: 'button', class: 'rm-chip on', title: `Remove ${v}`, onclick: () => apply(remove(conds, { ...c, values: [v] })) }, `${v} ×`)))
        : h('span', { class: 'sf-values' }, h('input', { class: 'num', type: 'number', min: '0', value: String(c.n), 'aria-label': `${f ? f.label : c.field}: number`, onchange: (/** @type {Event} */ e) => { const n = Number(/** @type {HTMLInputElement} */ (e.target).value); if (Number.isFinite(n) && n >= 0) swap({ n }); } }), f?.unit || ''),
      h('button', { type: 'button', class: 'rm-sort sf-x', 'aria-label': `Remove: ${data ? condWords(data, c) : c.field}`, title: 'Remove this condition', onclick: () => apply(conds.filter((y) => y !== c)) }, '×'));
  }

  function draw() {
    if (!open) return;
    const known = data, ok = !!known && !note;
    say.hidden = !note;
    say.textContent = note;
    body.hidden = !ok;
    offers = ok && known ? suggest(known, keys(), conds, input.value) : [];
    const typed = ok && !!input.value.trim();
    offersEl.hidden = !typed;
    input.setAttribute('aria-expanded', String(typed));
    offersEl.replaceChildren(...(offers.length ? offers.map((s, i) => h('button', { type: 'button', role: 'option', 'aria-selected': String(i === active), class: `sf-offer${i === active ? ' on' : ''}`, onclick: () => take(s) }, h('span', null, s.label), h('span', { class: 'rm-n' }, `${s.n}`)))
      : [h('p', { class: 'sf-note' }, 'Nothing in these sequences is called that. The values below are what there is.')]));
    if (!ok || !known) return;
    const top = body.scrollTop, all = keyed(), some = all.filter((x) => find(known.recordings, conds, [String(x.split_sha)]).length);
    condsEl.replaceChildren(...conds.map(condRow));
    const groups = facets(known, keys(), conds), tags = groups.filter((g) => g.field.kind === 'tags'), numbers = groups.filter((g) => g.field.kind === 'number');
    facetsEl.replaceChildren(
      ...tags.map((g) => h('div', { class: 'sf-facet' }, h('span', { class: 'sf-name' }, g.field.label), h('span', { class: 'sf-values' }, g.values.map((v) => {
        const c = /** @type {Cond} */ ({ field: g.field.id, op: v.on || 'is', values: [v.value] });
        return h('button', { type: 'button', class: `rm-chip${v.on ? ' on' : ''}${v.on === 'not' ? ' sf-not' : ''}`, 'aria-pressed': String(!!v.on), disabled: !v.n && !v.on, onclick: () => apply(v.on ? remove(conds, c) : add(conds, c)) }, v.value, ' ', h('span', { class: 'rm-n' }, String(v.n)));
      })))),
      numbers.length ? h('div', { class: 'sf-facet' }, h('span', { class: 'sf-name' }, 'With'), h('span', { class: 'sf-values' }, numbers.map((g) => h('button', { type: 'button', class: `rm-chip${g.values[0].on ? ' on' : ''}`, 'aria-pressed': String(!!g.values[0].on), disabled: !g.values[0].n && !g.values[0].on,
        title: 'Adds "at least 1"; change the number above', onclick: () => apply(g.values[0].on ? conds.filter((c) => c.field !== g.field.id) : add(conds, { field: g.field.id, op: 'min', n: 1 })) }, g.field.label, ' ', h('span', { class: 'rm-n' }, String(g.values[0].n)))))) : '');
    countEl.textContent = conds.length ? `${some.length} of ${all.length} sequences` : `All ${all.length} sequences`;
    clearBtn.hidden = !conds.length;
    const now = ctx.store.getState().seq;
    listEl.replaceChildren(...some.slice(0, shown).map((x) => h('button', { type: 'button', class: `sf-row${x.id === now ? ' on' : ''}`, 'aria-current': x.id === now ? 'true' : undefined, onclick: () => { ctx.store.set({ seq: x.id }); close(); } },
      h('span', { class: 'sf-id' }, String(x.id)), h('span', { class: 'sf-what' }, rowWords(known, String(x.split_sha)) || 'nothing known'))),
    some.length > shown ? h('button', { type: 'button', class: 'rm-pick', onclick: () => { shown += PAGE; draw(); } }, `Show ${Math.min(PAGE, some.length - shown)} more`) : '',
    some.length ? '' : h('p', { class: 'sf-note' }, 'No sequence has all of this. Take one condition away.'));
    body.scrollTop = top;
  }

  function show() {
    open = true;
    pop.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    const r = button.getBoundingClientRect();
    pop.style.left = `${Math.max(8, Math.min(r.left, innerWidth - pop.offsetWidth - 8))}px`;
    pop.style.top = `${r.bottom + 6}px`;
    pop.style.maxHeight = `${Math.max(240, innerHeight - r.bottom - 20)}px`;
    note = '';
    draw();
    void load();                        // the facts can have grown since the last time
    input.focus();
    document.addEventListener('pointerdown', outside, true);
    document.addEventListener('keydown', esc, true);
  }
  function close() {
    open = false;
    clearTimeout(again);
    pop.hidden = true;
    button.setAttribute('aria-expanded', 'false');
    document.removeEventListener('pointerdown', outside, true);
    document.removeEventListener('keydown', esc, true);
  }
  const outside = (/** @type {PointerEvent} */ e) => { if (!root.contains(/** @type {Node} */ (e.target))) close(); };
  const esc = (/** @type {KeyboardEvent} */ e) => { if (e.key === 'Escape') { e.stopPropagation(); e.preventDefault(); close(); button.focus(); } };

  function update() {
    const f = filterNow();
    if (!f && data && conds.length) { conds = []; draw(); }                 // another run or night was chosen
    button.classList.toggle('active', !!f);
    const text = f ? `Find · ${keyed().filter((x) => f.keys.includes(x.split_sha)).length}` : 'Find';
    if (button.textContent !== text) button.textContent = text;
    button.title = f ? `Only sequences with: ${data ? conds.map((c) => condWords(/** @type {any} */ (data), c)).join(', ') : 'the conditions'}. Click to change` : 'Find a sequence by road, light, weather, speed or objects';
  }
  return { root, update, close };          // the page calls update() once it has the sequences: nothing of the host is asked before
}
