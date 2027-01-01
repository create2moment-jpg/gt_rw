// @ts-check
/**
 * The run menu of the top bar: a button in the place of run A that opens a list to search (a day, part of a name or config), filter by kind and
 * sort by date. One line per run; the id, the output folder, Copy and Delete are in the details of one row. A night has Play (Sensor Player with
 * the sensor state and its boxes) and Scorecard. Delete moves to the trash and can be undone; "Select" ticks several captures to delete them together.
 *
 *     const menu = createRunMenu(ctx, { runs, pick, nights });   topbar.append(menu.button);   menu.update() once, and when the runs or the run on screen changed
 *
 * Keys in the search field: ↑ ↓ PageUp PageDown choose, Enter opens, → shows the details of the chosen row (← hides them), Esc closes; the focus
 * goes back to the button. The logic is run_menu_logic.js (tests/frontend/test_run_menu.js). Nodes and text nodes only, no HTML from data.
 */
import { h, clear, copyText } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { openCompareNights } from './compare_nights.js';
import { StorageApi } from './storage_api.js';
import { shownOn } from './shown_model.js';
import { buttonLabel, pickable, pickedWords, deletable, deleteWords, filterEntries, groupByDay, kindChips, moveActive, parseQuery, runEntries, sortEntries, timeLabel, whenLabel, KINDS } from './run_menu_logic.js';

/** @typedef {import('./run_menu_logic.js').Entry} Entry */
/** @typedef {import('./run_menu_logic.js').Kind} Kind */
/** @typedef {ReturnType<typeof import('./night_menu.js').createNightMenu>} NightMenu */

const PAGE = 150;           // rows drawn at once: a setup with hundreds of captures stays quick
const KIND_WORD = Object.fromEntries(KINDS.map((k) => [k.id, k.label]));
let serial = 0;

/**
 * @param {import('../registry.js').AppContext} ctx
 * @param {{runs: () => any[], pick: (run: string) => void, nights: NightMenu, storage?: Pick<StorageApi, 'inventory' | 'trash' | 'restore'>}} host
 * runs: the rows of GET /api/runs (the same array until they are read again); pick: show this capture
 */
export function createRunMenu(ctx, host) {
  const uid = `rm${++serial}`;
  const storageApi = host.storage || new StorageApi(ctx.client.base || '');
  const st = { open: false, query: '', kind: /** @type {Kind | ''} */ (''), order: /** @type {'new' | 'old'} */ ('new'), active: '', details: '', shown: PAGE, /** ticking captures to delete */ picking: false };
  /** @type {Set<string>} */ const picked = new Set();
  /** what Storage knows: the folder of the captures, and size and protection of the scanned ones */
  const storage = { on: false, root: '', runs: /** @type {Map<string, {protected: string[], bytes: number | null}> | null} */ (null) };
  /** @type {Entry[]} */ let entries = [];
  /** @type {any[] | null} */ let seenRuns = null;
  let stale = true, seenRun = /** @type {string | null | undefined} */ (undefined);
  let seenShown = /** @type {import('./shown_model.js').Shown | null} */ (null);
  /** @type {Entry[]} the rows in the list now, in order */ let listed = [];

  // ------------------------------------------------------------------ elements
  const label = h('span', { class: 'run-btn-label' });
  const button = /** @type {HTMLButtonElement} */ (h('button', { class: 'run-btn', type: 'button', 'aria-haspopup': 'dialog', 'aria-expanded': 'false', 'aria-controls': `${uid}-pop`,
    onclick: () => (st.open ? close() : open()),
    onpointerenter: () => { void host.nights.refresh(); },                       // a night that ended meanwhile
    onkeydown: (/** @type {KeyboardEvent} */ ev) => { if (ev.key === 'ArrowDown' && !st.open) { ev.preventDefault(); open(); } } },
  label, h('span', { class: 'run-btn-caret', 'aria-hidden': 'true' }, '▾')));
  const search = /** @type {HTMLInputElement} */ (h('input', { class: 'input rm-search', type: 'text', role: 'combobox', autocomplete: 'off', spellcheck: 'false', 'aria-label': 'Search the runs',
    'aria-expanded': 'true', 'aria-controls': `${uid}-list`, 'aria-autocomplete': 'list', placeholder: 'Search: today, 31 dec, a name or a config',
    oninput: () => { st.query = search.value; st.shown = PAGE; st.active = ''; st.details = ''; draw(); }, onkeydown: onKey }));
  const chips = h('div', { class: 'rm-chips', role: 'radiogroup', 'aria-label': 'Kind of run' });
  const sort = /** @type {HTMLButtonElement} */ (h('button', { class: 'rm-sort', type: 'button', onclick: () => { st.order = st.order === 'new' ? 'old' : 'new'; draw(); search.focus(); } }));
  const pickBtn = /** @type {HTMLButtonElement} */ (h('button', { class: 'rm-pick', type: 'button', title: 'Tick several captures and delete them together', onclick: () => setPicking(!st.picking) }));
  const list = h('div', { class: 'rm-list', role: 'listbox', id: `${uid}-list`, 'aria-label': 'Runs' });
  const countEl = h('span', { class: 'rm-count', role: 'status' });
  const keysEl = h('span', { class: 'rm-keys', 'aria-hidden': 'true' }, '↑↓ choose · Enter open · → details · Esc close');
  const pickBar = h('span', { class: 'rm-pickbar' });
  const pop = h('div', { class: 'rm-pop', id: `${uid}-pop`, role: 'dialog', 'aria-label': 'Runs', hidden: true },
    h('div', { class: 'rm-head' }, search),
    h('div', { class: 'rm-tools' }, chips, sort, pickBtn),
    list,
    h('div', { class: 'rm-foot' }, countEl, keysEl, pickBar));
  const dialog = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'st-dialog rm-dialog', 'aria-label': 'Delete' }));

  // ------------------------------------------------------------------ data
  const current = () => ctx.store.getState().run || null;
  /** The row of what is on screen: a run, or the night whose results the player shows on the original data. */
  const onScreen = () => { const s = shownOn(current()); return s ? s.key : current(); };
  const rowId = (/** @type {string} */ key) => `${uid}-o-${key.replace(/[^A-Za-z0-9_-]/g, (c) => `.${c.charCodeAt(0).toString(36)}`)}`;
  const guards = () => ({ onScreen: [current(), ctx.store.getState().runB || null], storage: storage.runs, storageOn: storage.on, nightsOn: host.nights.infos() !== null });

  function refresh() {
    entries = runEntries(host.runs(), host.nights.list(), host.nights.infos(), { root: storage.root, trashed: host.nights.trashed(), problem: host.nights.problem ? host.nights.problem() : '' });
    seenRuns = host.runs();
    stale = false;
  }

  /** What Storage knows; without it (the plugin is off, or this machine may not read it) captures have no folder and no Delete. */
  async function readStorage() {
    try {
      const doc = await storageApi.inventory();
      const inv = doc && doc.inventory;
      storage.on = true;
      storage.root = String((inv && inv.root) || (doc && doc.disk && doc.disk.path) || '');
      storage.runs = inv && Array.isArray(inv.runs) ? new Map(inv.runs.map((/** @type {any} */ r) => [String(r.run_id), { protected: Array.isArray(r.protected) ? r.protected : [], bytes: typeof r.bytes === 'number' ? r.bytes : null }])) : null;
    } catch { storage.on = false; storage.root = ''; storage.runs = null; }
    stale = true;
    if (st.open) draw();
  }

  // ------------------------------------------------------------------ the button
  /** The runs, the nights or the run on screen changed. Cheap when nothing did (the top bar calls it on every frame). @param {boolean} [force] */
  function update(force = false) {
    const run = current();
    const shown = shownOn(run);
    if (!force && !stale && run === seenRun && shown === seenShown && host.runs() === seenRuns) return;
    refresh();
    seenRun = run;
    seenShown = shown;
    const e = entries.find((x) => x.key === onScreen());
    label.textContent = buttonLabel(e, shown ? shown.title : run);
    const full = e ? [e.time === null ? '' : whenLabel(e.time), e.title, e.id === e.title ? '' : e.id].filter(Boolean).join(' · ') : run || 'none';
    button.title = `Run (A): ${full}\nClick to search the runs, play a night or delete one`;
    button.setAttribute('aria-label', `Run A: ${full}. Open the list of runs`);
    if (st.open) draw();
  }

  // ------------------------------------------------------------------ open and close
  function place() {
    const r = button.getBoundingClientRect(), vw = document.documentElement.clientWidth, vh = document.documentElement.clientHeight;
    const width = Math.min(640, vw - 16), top = Math.round(r.bottom + 6);
    pop.style.width = `${width}px`;
    pop.style.left = `${Math.max(8, Math.min(Math.round(r.left), vw - width - 8))}px`;
    pop.style.top = `${top}px`;
    pop.style.maxHeight = `${Math.max(220, vh - top - 12)}px`;
  }
  const outside = (/** @type {Event} */ ev) => { const t = /** @type {Node} */ (ev.target); if (!pop.contains(t) && !button.contains(t) && !dialog.contains(t)) close(false); };
  const onFocus = (/** @type {FocusEvent} */ ev) => { const t = /** @type {Node | null} */ (ev.target); if (t && t !== document.body && !dialog.open) outside(ev); };

  function open() {
    if (st.open) return;
    Object.assign(st, { open: true, query: '', active: '', details: '', shown: PAGE, picking: false });
    picked.clear();      // the newest on top: last night is the first thing to see
    search.value = '';
    if (!pop.isConnected) document.body.append(pop, dialog);
    pop.hidden = false;
    button.setAttribute('aria-expanded', 'true');
    update(true);
    place();
    draw();
    search.focus();
    list.scrollTop = 0;
    document.addEventListener('pointerdown', outside, true);
    document.addEventListener('focusin', onFocus, true);
    window.addEventListener('resize', place);
    void host.nights.refresh();
    void readStorage();
  }

  /** @param {boolean} [focus] the focus goes back to the button (not when the user clicked elsewhere) */
  function close(focus = true) {
    if (!st.open) return;
    st.open = false;
    pop.hidden = true;
    button.setAttribute('aria-expanded', 'false');
    search.removeAttribute('aria-activedescendant');
    document.removeEventListener('pointerdown', outside, true);
    document.removeEventListener('focusin', onFocus, true);
    window.removeEventListener('resize', place);
    if (focus) button.focus();
  }

  // ------------------------------------------------------------------ several at once
  /** @param {boolean} on */
  function setPicking(on) {
    Object.assign(st, { picking: on, details: '' });
    picked.clear();
    draw();
    search.focus();
  }
  /** @param {Entry} e */
  function tick(e) {
    const may = pickable(e, guards());
    if (!may.ok) { toast(may.why, 'warn'); return; }
    if (!picked.delete(e.key)) picked.add(e.key);
    st.active = e.key;
    draw();
  }
  /** The foot of the list while ticking. @param {Entry[]} found everything the search and the chip leave, also what is not drawn */
  function drawPickBar(found) {
    const g = guards(), can = found.filter((e) => pickable(e, g).ok), chosen = entries.filter((e) => picked.has(e.key));
    pickBtn.textContent = st.picking ? 'Done' : 'Select';
    pickBtn.hidden = !st.picking && !entries.some((e) => pickable(e, g).ok);
    keysEl.hidden = st.picking;
    pickBar.hidden = !st.picking;
    clear(pickBar);
    if (!st.picking) return;
    countEl.textContent = pickedWords(chosen, storage.runs);
    const every = can.length > 0 && can.every((e) => picked.has(e.key));
    pickBar.append(
      h('button', { class: 'btn btn-sm', type: 'button', disabled: !can.length, title: 'All captures the search and the chosen kind leave in the list', onclick: () => { for (const e of can) { if (every) picked.delete(e.key); else picked.add(e.key); } draw(); } },
        every ? 'Select none' : `Select all ${can.length.toLocaleString('en-US')} in the list`),
      h('button', { class: 'btn btn-sm rs-danger', type: 'button', disabled: !chosen.length, onclick: () => askDeleteMany(chosen) }, 'Move to trash…'));
  }

  // ------------------------------------------------------------------ the list
  function draw() {
    if (stale) refresh();
    const q = parseQuery(st.query), all = entries, run = onScreen();
    const kinds = kindChips(all, q);
    if (st.kind && !kinds.some((c) => c.id === st.kind)) st.kind = '';
    const found = sortEntries(filterEntries(all, q, st.kind), st.order);
    listed = found.slice(0, st.shown);
    if (st.active && !listed.some((e) => e.key === st.active)) st.active = '';
    if (!st.active && listed.length && st.query.trim()) st.active = listed[0].key;      // Enter opens the best match
    if (st.details && st.details !== st.active) st.details = '';

    clear(chips);
    for (const c of kinds) {
      chips.append(h('button', { class: `rm-chip ${c.id === st.kind ? 'on' : ''}`, type: 'button', role: 'radio', 'aria-checked': c.id === st.kind ? 'true' : 'false', disabled: c.n === 0 && c.id !== st.kind,
        onclick: () => { st.kind = c.id; st.shown = PAGE; draw(); search.focus(); } }, c.label, h('span', { class: 'rm-n' }, String(c.n))));
    }
    sort.textContent = st.order === 'new' ? 'Newest first' : 'Oldest first';
    sort.title = st.order === 'new' ? 'Newest first. Click: oldest first' : 'Oldest first. Click: newest first';
    sort.hidden = found.length < 2;

    clear(list);
    if (!all.length) list.append(emptyPart('No runs yet', 'A capture or a night started in Run Control appears here when it has finished.', 'Open Run Control', () => { close(); ctx.navigate('launcher'); }));
    else if (!found.length) {
      list.append(emptyPart(st.query.trim() ? `Nothing matches “${st.query.trim()}”` : 'Nothing of this kind', 'Try a day (today, 31 dec, 2026-12-31), part of a name or config, or another kind.',
        'Show all', () => { st.query = ''; search.value = ''; st.kind = ''; draw(); search.focus(); }));
    }
    for (const g of groupByDay(listed)) {
      const head = h('div', { class: 'rm-day', id: `${uid}-g-${list.childElementCount}` }, g.label, h('span', { class: 'rm-n' }, String(g.entries.length)));
      const group = h('div', { class: 'rm-group', role: 'group', 'aria-labelledby': head.id }, head);
      for (const e of g.entries) group.append(rowOf(e, run));
      list.append(group);
    }
    if (found.length > listed.length) {
      list.append(h('button', { class: 'rm-all', type: 'button', onclick: () => { st.shown += PAGE * 4; draw(); search.focus(); } }, `Show more (${(found.length - listed.length).toLocaleString('en-US')} older or later ones are not listed)`));
    }
    countEl.textContent = found.length === all.length ? `${all.length.toLocaleString('en-US')} ${all.length === 1 ? 'run' : 'runs'}` : `${found.length.toLocaleString('en-US')} of ${all.length.toLocaleString('en-US')} runs`;
    for (const k of picked) if (!all.some((e) => e.key === k)) picked.delete(k);
    drawPickBar(found);
    if (st.active) search.setAttribute('aria-activedescendant', rowId(st.active)); else search.removeAttribute('aria-activedescendant');
  }

  /** @param {string} title @param {string} hint @param {string} action @param {() => void} run */
  function emptyPart(title, hint, action, run) {
    return h('div', { class: 'rm-empty' }, h('b', null, title), h('span', null, hint), h('button', { class: 'btn btn-sm', type: 'button', onclick: run }, action));
  }

  /** A line while ticking: a box in place of the buttons. @param {Entry} e @param {boolean} active */
  function pickRow(e, active) {
    const may = pickable(e, guards()), on = picked.has(e.key);
    return h('div', { class: `rm-item ${active ? 'active' : ''} ${may.ok ? '' : 'rm-off'}`, 'data-key': e.key },
      h('div', { class: 'rm-row', role: 'option', id: rowId(e.key), 'aria-selected': on ? 'true' : 'false', 'aria-disabled': may.ok ? null : 'true', title: may.ok ? 'Tick or untick' : may.why, onclick: () => tick(e) },
        h('span', { class: `rm-tick ${on ? 'on' : ''}`, 'aria-hidden': 'true' }, on ? '✓' : ''),
        h('span', { class: 'rm-time' }, e.time === null ? '' : timeLabel(e.time)),
        h('span', { class: 'rm-title' }, e.title),
        st.kind || e.kind === 'original' ? null : h('span', { class: 'rm-kind' }, KIND_WORD[e.kind]),
        h('span', { class: `rm-facts ${e.error ? 'rm-bad' : ''}` }, e.error ? 'cannot be read' : e.facts)));
  }

  /** One line of the list, with its details when they are open. @param {Entry} e @param {string | null} run the run on screen */
  function rowOf(e, run) {
    const here = e.key === run, active = e.key === st.active, openDetails = e.key === st.details;
    if (st.picking) return pickRow(e, active);
    const option = h('div', { class: 'rm-row', role: 'option', id: rowId(e.key), 'aria-selected': here ? 'true' : 'false', 'aria-disabled': e.error ? 'true' : null,
      title: e.error ? `Cannot be opened: ${e.error}` : e.night ? 'Click: play it in the Sensor Player when that is open, else its Scorecard' : here ? 'On screen now' : 'Show this run',
      onclick: () => act(e) },
    h('span', { class: 'rm-mark', 'aria-hidden': 'true' }, here ? '✓' : ''),
    h('span', { class: 'rm-time' }, e.time === null ? '' : timeLabel(e.time)),
    h('span', { class: 'rm-title' }, e.title),
    st.kind || e.kind === 'original' ? null : h('span', { class: 'rm-kind' }, KIND_WORD[e.kind]),
    h('span', { class: `rm-facts ${e.error ? 'rm-bad' : ''}` }, e.error ? 'cannot be read' : here ? [e.facts, 'on screen'].filter(Boolean).join(' · ') : e.facts));
    const more = h('button', { class: 'rm-more', type: 'button', tabindex: '-1', 'aria-expanded': openDetails ? 'true' : 'false', 'aria-label': `Details of ${e.title}`, title: 'Id, folder, delete (→)',
      onclick: () => { st.active = e.key; st.details = openDetails ? '' : e.key; draw(); search.focus(); } }, h('span', { 'aria-hidden': 'true' }, '›'));
    const item = h('div', { class: `rm-item ${active ? 'active' : ''} ${openDetails ? 'open' : ''} ${e.error ? 'bad' : ''}`, 'data-key': e.key,
      onpointermove: () => { if (st.active !== e.key && !st.details) setActive(e.key, false); } },
    option,
    e.night ? h('button', { class: 'btn btn-sm rm-play', type: 'button', tabindex: '-1', title: 'Sensor Player: a recording of this night with the sensor state and the boxes of this run', onclick: () => play(e) }, '▶ Play') : null,
    more);
    return openDetails ? h('div', { class: 'rm-block' }, item, detailsOf(e, here)) : item;
  }

  /** @param {string} name @param {string} value @param {string} what for the toast */
  function fact(name, value, what) {
    const copy = /** @type {HTMLButtonElement} */ (h('button', { class: 'rm-link', type: 'button', 'aria-label': `Copy the ${what}`, onclick: async () => {
      if (await copyText(value)) { copy.textContent = 'Copied'; setTimeout(() => { copy.textContent = 'Copy'; }, 1200); } else toast(`Copy is not available here, select it: ${value}`, 'warn');
    } }, 'Copy'));
    return [h('dt', null, name), h('dd', null, h('span', { class: 'rm-value' }, value), copy)];
  }

  /** The part below a row: what it is, id and folder with Copy, and what can be done with it. @param {Entry} e @param {boolean} here it is on screen */
  function detailsOf(e, here) {
    const del = deletable(e, guards());
    const dl = h('dl', { class: 'rm-facts-list' }, ...(e.time === null ? [] : [h('dt', null, 'Made'), h('dd', null, whenLabel(e.time))]),
      ...fact(e.night ? 'Run' : 'Id', e.id, 'id'), ...(e.folder ? fact('Folder', e.folder, 'folder') : []));
    const main = e.night
      ? [h('button', { class: 'btn btn-primary', type: 'button', onclick: () => play(e) }, '▶ Play'),
        h('button', { class: 'btn', type: 'button', title: 'How good this model is, where it is weak and why', onclick: () => scorecard(e) }, 'Scorecard'),
        h('button', { class: 'btn', type: 'button', title: 'Tick more nights and see them together in the Scorecard', onclick: () => { close(false); openCompareNights(ctx, { ticked: [e.id] }); } }, 'Compare …')]
      : e.error ? [] : [h('button', { class: 'btn btn-primary', type: 'button', disabled: here, onclick: () => act(e) }, here ? 'On screen' : 'Show')];
    return h('div', { class: 'rm-details', role: 'group', 'aria-label': `Details of ${e.title}` },
      e.error ? h('p', { class: 'rm-bad' }, `It cannot be opened: ${e.error}`) : null,
      ...e.details.map((t) => h('p', null, t)),
      dl,
      h('div', { class: 'rm-actions' }, ...main, h('span', { class: 'rm-grow' }),
        del.ok ? h('button', { class: 'btn rm-delete', type: 'button', title: 'Moves it to the trash. It can be restored on the Storage page', onclick: () => { void askDelete(e); } }, 'Delete…')
          : del.why ? h('span', { class: 'rm-why' }, del.why) : null));
  }

  // ------------------------------------------------------------------ keys
  /** @param {string} key @param {boolean} [scroll] */
  function setActive(key, scroll = true) {
    if (key === st.active) return;
    const was = st.active && list.querySelector(`.rm-item[data-key="${CSS.escape(st.active)}"]`);
    if (was) was.classList.remove('active');
    st.active = key;
    const now = key && list.querySelector(`.rm-item[data-key="${CSS.escape(key)}"]`);
    if (now) now.classList.add('active');
    if (key) search.setAttribute('aria-activedescendant', rowId(key)); else search.removeAttribute('aria-activedescendant');
    if (scroll) scrollToActive();
  }
  function scrollToActive() {
    const el = st.active && list.querySelector(`.rm-item[data-key="${CSS.escape(st.active)}"]`);
    if (el) (el.closest('.rm-block') || el).scrollIntoView({ block: 'nearest' });
  }

  /** @param {KeyboardEvent} ev */
  function onKey(ev) {
    const keys = listed.map((e) => e.key);
    const move = (/** @type {number} */ d) => { ev.preventDefault(); const to = moveActive(keys, st.active, d); if (st.details && to !== st.details) { st.details = ''; st.active = to; draw(); scrollToActive(); } else setActive(to); };
    const atEnd = search.selectionStart === search.value.length && search.selectionEnd === search.value.length;
    if (ev.key === 'ArrowDown') move(1);
    else if (ev.key === 'ArrowUp') move(-1);
    else if (ev.key === 'PageDown') move(8);
    else if (ev.key === 'PageUp') move(-8);
    else if (ev.key === 'End' && ev.ctrlKey) move(Infinity);
    else if (ev.key === 'Home' && ev.ctrlKey) move(-Infinity);
    else if (ev.key === 'Enter') { ev.preventDefault(); const e = listed.find((x) => x.key === st.active); if (e) act(e); }
    else if (ev.key === 'ArrowRight' && !st.picking && atEnd && st.active && st.details !== st.active) { ev.preventDefault(); st.details = st.active; draw(); scrollToActive(); }
    else if (ev.key === 'ArrowLeft' && st.details) { ev.preventDefault(); st.details = ''; draw(); }
  }
  pop.addEventListener('keydown', (/** @type {KeyboardEvent} */ ev) => { if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); if (st.picking) setPicking(false); else close(); } });

  // ------------------------------------------------------------------ what a row does
  /** A click or Enter. @param {Entry} e */
  function act(e) {
    if (st.picking) { tick(e); return; }
    if (e.error) { st.active = e.key; st.details = e.key; draw(); scrollToActive(); return; }
    if (e.night) { play(e); return; }
    close();
    if (e.key !== onScreen()) host.pick(e.id);
  }
  /** @param {Entry} e */
  function play(e) {
    if (!e.night) return;
    close();
    toast('Opening the results of this run …');
    void host.nights.play(e.night);
  }
  /** @param {Entry} e */
  function scorecard(e) {
    if (!e.night) return;
    close();
    void host.nights.scorecard(e.night);
  }

  // ------------------------------------------------------------------ delete
  const say = (/** @type {any} */ err) => String((err && err.message) || err);

  /** After the trash changed: the lists are read again. */
  async function reread() {
    ctx.bus.emit('runs-refresh', {});
    await Promise.all([host.nights.refresh(), readStorage()]);
    update(true);
  }

  /** @param {Entry} e */
  async function askDelete(e) {
    /** @type {{bytes?: number | null, complete?: boolean, folder?: string}} */ let measured = {};
    if (e.night) {
      try { measured = await host.nights.trash(e.id, true); } catch (err) { toast(`It cannot be deleted: ${say(err)}`, 'error'); return; }
    } else {
      const known = storage.runs ? storage.runs.get(e.id) : undefined;
      measured = { bytes: known ? known.bytes : null };
    }
    const w = deleteWords(e, measured);
    const ok = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn rs-danger', type: 'button' }, w.ok));
    const cancel = h('button', { class: 'btn', type: 'button', onclick: () => dialog.close() }, 'Cancel');
    ok.onclick = async () => {
      ok.disabled = true;
      try { await remove(e, w.name); } finally { dialog.close(); }
    };
    clear(dialog).append(h('h3', null, w.title), h('p', { class: 'rm-dialog-name' }, w.name), ...w.lines.map((t) => h('p', null, t)),
      w.folder ? h('p', { class: 'rm-value' }, w.folder) : null, h('div', { class: 'st-row rm-dialog-btns' }, cancel, ok));
    dialog.onclose = () => { if (st.open) search.focus(); };
    if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', '');
    cancel.focus();                                       // Enter must not delete
  }

  /** The ticked captures, after one confirmation. @param {Entry[]} chosen */
  function askDeleteMany(chosen) {
    const words = pickedWords(chosen, storage.runs);
    const ok = /** @type {HTMLButtonElement} */ (h('button', { class: 'btn rs-danger', type: 'button' }, `Move ${chosen.length} to trash`));
    const cancel = h('button', { class: 'btn', type: 'button', onclick: () => dialog.close() }, 'Cancel');
    ok.onclick = async () => { ok.disabled = true; ok.textContent = 'Moving …'; try { await removeMany(chosen); } finally { dialog.close(); } };
    clear(dialog).append(h('h3', null, `Delete ${chosen.length === 1 ? 'this capture' : `these ${chosen.length} captures`}?`), h('p', { class: 'rm-dialog-name' }, words),
      h('ul', { class: 'rm-dialog-list' }, chosen.map((e) => h('li', null, `${e.time === null ? '' : `${whenLabel(e.time)} · `}${e.title}${e.facts ? ` · ${e.facts}` : ''}`))),
      h('p', null, 'Their folders go to the trash. Nights and original data are not touched.'), h('p', null, 'You can restore them on the Storage page. The space is free once you empty the trash there.'),
      h('div', { class: 'st-row rm-dialog-btns' }, cancel, ok));
    dialog.onclose = () => { if (st.open) search.focus(); };
    if (typeof dialog.showModal === 'function') dialog.showModal(); else dialog.setAttribute('open', '');
    cancel.focus();
  }

  /** @param {Entry[]} chosen */
  async function removeMany(chosen) {
    /** @type {string[]} */ const gone = [], failed = [];
    for (const e of chosen) {                              // one after the other: each is a rename, and a refusal stops only its own
      try { gone.push(String((await storageApi.trash(e.id)).trash_id || '')); picked.delete(e.key); } catch (err) { failed.push(`${e.id}: ${say(err)}`); }
    }
    if (failed.length) toast(`Not deleted: ${failed.join('; ')}`, 'error');
    const back = gone.filter(Boolean);
    if (gone.length) {
      ctx.bus.emit('toast', { message: `${gone.length} moved to the trash. Restore them on the Storage page.`, kind: 'info', ...(back.length ? { action: { label: 'Undo', run: async () => {
        /** @type {string[]} */ const bad = [];
        for (const id of back) { try { await storageApi.restore(id); } catch (err) { bad.push(say(err)); } }
        if (bad.length) toast(`${bad.length} could not be restored: ${bad.join('; ')}. Look on the Storage page.`, 'error'); else toast(`${back.length} restored`);
        await reread();
      } } } : {}) });
    }
    if (!failed.length) st.picking = false;
    await reread();
  }

  /** @param {Entry} e @param {string} name */
  async function remove(e, name) {
    try {
      const out = e.night ? await host.nights.trash(e.id, false) : await storageApi.trash(e.id);
      const id = out && out.trash_id ? String(out.trash_id) : '';
      st.details = '';
      ctx.bus.emit('toast', { message: `Moved to the trash: ${name}. Restore it on the Storage page.`, kind: 'info',
        ...(id ? { action: { label: 'Undo', run: async () => {
          try { await (e.night ? host.nights.restore(e.id, id) : storageApi.restore(id)); toast(`Restored: ${name}`); }
          catch (err) { toast(`It could not be restored: ${say(err)}. Look on the Storage page.`, 'error'); }
          await reread();
        } } } : {}) });
    } catch (err) {
      toast(`Nothing was deleted: ${say(err)}`, 'error');
    }
    await reread();
  }

  return { button, update, /** the nights changed */ invalidate: () => { stale = true; update(true); }, open, close, isOpen: () => st.open, /** for tests */ el: pop };
}
