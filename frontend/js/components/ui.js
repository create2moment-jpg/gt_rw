// @ts-check
/**
 * Small DOM building blocks: state placeholders, cards, badges, controls, async loader.
 */
import { h, clear, isAbortError } from '../core/util.js';
import { bus } from '../core/events.js';

/** @param {string} [msg] */
export function loading(msg = 'Loading…') {
  return h('div', { class: 'state state-loading', role: 'status', 'aria-live': 'polite' }, h('span', { class: 'spinner', 'aria-hidden': 'true' }), msg);
}

/** @param {string} msg @param {string} [hint] */
export function empty(msg, hint) {
  return h('div', { class: 'state state-empty' }, h('div', null, msg), hint ? h('div', { class: 'state-hint' }, hint) : null);
}

/** The backend said that a sequence has no such frame (a 404 "... has no frame N"). @param {any} err */
export function isMissingFrame(err) {
  return !!err && err.status === 404 && /\bhas no frame\b/.test(String(err.message || ''));
}

/**
 * @param {any} err
 * @param {(() => void)} [retry]
 */
export function errorBox(err, retry) {
  const msg = err && err.message ? err.message : String(err);
  const status = err && err.status ? ` (HTTP ${err.status})` : '';
  return h('div', { class: 'state state-error', role: 'alert' },
    h('div', { class: 'state-title' }, `Failed to load${status}`),
    h('div', { class: 'state-hint mono' }, msg),
    retry ? h('button', { class: 'btn', onclick: retry }, 'Retry') : null,
    isMissingFrame(err) ? h('button', { class: 'btn', 'data-role': 'first-frame', title: 'Show the first frame this sequence has', onclick: () => bus.emit('goto-first-frame', {}) }, 'Go to first frame') : null);
}

/**
 * @param {string} text
 * @param {string} [kind] css modifier: tp, fp, fn, below, ignored, learned, memory, warn, hyp, neutral
 * @param {string} [title]
 */
export function badge(text, kind = 'neutral', title) {
  return h('span', { class: `badge badge-${kind}`, title: title || null }, text);
}

/**
 * Contextual badge for a model note (manifest.model.notes); null when there is no note, so views
 * without notes stay neutral. Hover shows the note text and reference.
 * @param {{id: string, level?: string, text: string, ref?: string | null} | null} note
 */
export function noteBadge(note) {
  if (!note) return null;
  return badge(note.id || 'note', 'note', `${note.text}${note.ref ? `\n(${note.ref})` : ''}`);
}

/**
 * Badge for a slot kind.
 * @param {string | null | undefined} kind learned | memory | radar | other
 * @param {string} [text] defaults to the kind
 * @param {string} [title]
 */
export function slotKindBadge(kind, text, title) {
  const k = kind === 'learned' || kind === 'memory' || kind === 'radar' ? kind : 'other';
  return badge(text ?? (kind || 'other'), k, title);
}

/**
 * Human-readable evidence: the backend sends an object (e.g. {gt_id, dist}), the mock a string.
 * @param {any} ev
 * @returns {string}
 */
export function evidenceText(ev) {
  if (ev === null || ev === undefined) return '';
  if (typeof ev === 'string') return ev;
  if (typeof ev !== 'object') return String(ev);
  return Object.entries(ev).map(([k, v]) => {
    let val = v;
    if (typeof v === 'number') val = Number.isInteger(v) ? String(v) : v.toFixed(3);
    else if (Array.isArray(v)) val = '[' + v.map((x) => (typeof x === 'number' && !Number.isInteger(x) ? x.toFixed(2) : String(x))).join(', ') + ']';
    else if (v && typeof v === 'object') val = JSON.stringify(v);
    return `${k}=${val}`;
  }).join(', ');
}

/**
 * Hypothesis badge: always visibly labelled "hypothesis" (design doc section 1).
 * @param {{code: string, label?: string, evidence?: any}} hyp
 * @param {{verdict?: string | null, onVerdict?: (v: string) => void}} [opts]
 */
export function hypBadge(hyp, opts = {}) {
  const v = opts.verdict || null;
  const el = h('span', { class: `hyp ${v ? 'hyp-' + v : ''}`, title: hyp.evidence ? `hypothesis · evidence: ${evidenceText(hyp.evidence)}` : 'hypothesis' },
    h('span', { class: 'hyp-tag' }, 'hypothesis'),
    h('span', { class: 'hyp-code' }, hyp.label || hyp.code));
  if (opts.onVerdict) {
    const mk = (/** @type {string} */ val, /** @type {string} */ label, /** @type {string} */ t) =>
      h('button', { class: `hyp-v ${v === val ? 'on' : ''}`, title: t, 'aria-pressed': v === val ? 'true' : 'false', onclick: (/** @type {Event} */ e) => { e.stopPropagation(); opts.onVerdict && opts.onVerdict(val); } }, label);
    el.append(mk('confirmed', '✓', 'Mark hypothesis as confirmed'), mk('rejected', '✗', 'Mark hypothesis as rejected'), mk('unsure', '?', 'Mark as unsure'));
  }
  return el;
}

/**
 * @param {string} title
 * @param {Node | string | null | Array<Node | string | null>} body
 * @param {{subtitle?: string, actions?: Node[], cls?: string, kind?: string}} [opts]
 */
export function card(title, body, opts = {}) {
  return h('section', { class: `card ${opts.cls || ''}` },
    h('header', { class: 'card-head' },
      h('h3', { class: 'card-title' }, title, opts.kind ? h('span', { class: `kind kind-${opts.kind}` }, opts.kind) : null),
      opts.subtitle ? h('span', { class: 'card-sub' }, opts.subtitle) : null,
      opts.actions ? h('div', { class: 'card-actions' }, ...opts.actions) : null),
    h('div', { class: 'card-body' }, body));
}

/**
 * Key/value grid.
 * @param {Array<[string, any]>} rows
 */
export function kv(rows) {
  const el = h('dl', { class: 'kv' });
  for (const [k, v] of rows) {
    el.append(h('dt', null, k), h('dd', null, v instanceof Node ? v : v === null || v === undefined ? '—' : String(v)));
  }
  return el;
}

/**
 * @param {Array<{value: string, label: string}>} options
 * @param {string | null} value
 * @param {(v: string) => void} onChange
 * @param {Record<string, any>} [attrs]
 */
export function selectEl(options, value, onChange, attrs = {}) {
  const el = /** @type {HTMLSelectElement} */ (h('select', { class: 'select', ...attrs, onchange: (/** @type {Event} */ e) => onChange(/** @type {HTMLSelectElement} */ (e.target).value) },
    options.map((o) => h('option', { value: o.value }, o.label))));
  el.value = value ?? '';
  return el;
}

/**
 * Toggle chips for a multi-select.
 * @param {Array<{value: string, label: string, color?: string}>} options
 * @param {Set<string>} selected
 * @param {(next: Set<string>) => void} onChange
 * @param {string} [ariaLabel]
 */
export function chips(options, selected, onChange, ariaLabel) {
  const wrap = h('div', { class: 'chips', role: 'group', 'aria-label': ariaLabel || null });
  for (const o of options) {
    const on = selected.has(o.value);
    wrap.append(h('button', {
      class: `chip ${on ? 'on' : ''}`, 'aria-pressed': on ? 'true' : 'false',
      style: o.color ? `--chip-color:${o.color}` : null,
      onclick: () => {
        const next = new Set(selected);
        if (next.has(o.value)) next.delete(o.value);
        else next.add(o.value);
        onChange(next);
      },
    }, o.label));
  }
  return wrap;
}

/**
 * Segmented single choice.
 * @param {Array<{value: string, label: string, title?: string}>} options
 * @param {string} value
 * @param {(v: string) => void} onChange
 * @param {string} [ariaLabel]
 */
export function segmented(options, value, onChange, ariaLabel) {
  return h('div', { class: 'seg', role: 'radiogroup', 'aria-label': ariaLabel || null },
    options.map((o) => h('button', {
      class: `seg-btn ${o.value === value ? 'on' : ''}`, role: 'radio', 'aria-checked': o.value === value ? 'true' : 'false',
      title: o.title || null, onclick: () => onChange(o.value),
    }, o.label)));
}

/** @param {string} message @param {'info' | 'warn' | 'error'} [kind] */
export function toast(message, kind = 'info') {
  bus.emit('toast', { message, kind });
}

/**
 * Async region: aborts the previous load, shows loading / error states, renders the result.
 * Usage: const r = asyncRegion(el); r.run(async (signal) => node)
 * @param {HTMLElement} container
 * @param {{loadingText?: string, keepContentWhileLoading?: boolean}} [opts]
 */
export function asyncRegion(container, opts = {}) {
  /** @type {AbortController | null} */
  let ctl = null;
  let gen = 0;
  /** @type {((signal: AbortSignal) => Promise<Node | null | undefined>) | null} */
  let lastLoader = null;
  const api = {
    /** @param {(signal: AbortSignal) => Promise<Node | null | undefined>} loader */
    async run(loader) {
      lastLoader = loader;
      if (ctl) ctl.abort();
      ctl = new AbortController();
      const my = ++gen;
      const signal = ctl.signal;
      let spinnerTimer = null;
      if (opts.keepContentWhileLoading && container.firstChild) {
        container.classList.add('is-stale');
      } else {
        // Delay the spinner slightly to avoid flicker on cached loads.
        spinnerTimer = setTimeout(() => {
          if (my === gen) {
            clear(container);
            container.append(loading(opts.loadingText));
          }
        }, 80);
      }
      try {
        const node = await loader(signal);
        if (my !== gen) return;
        if (spinnerTimer) clearTimeout(spinnerTimer);
        container.classList.remove('is-stale');
        clear(container);
        if (node) container.append(node);
      } catch (err) {
        if (spinnerTimer) clearTimeout(spinnerTimer);
        if (isAbortError(err) || my !== gen) return;
        console.error(err);
        container.classList.remove('is-stale');
        clear(container);
        container.append(errorBox(err, () => lastLoader && api.run(lastLoader)));
      }
    },
    abort() {
      if (ctl) ctl.abort();
      gen++;
    },
  };
  return api;
}

/**
 * Labelled number input.
 * @param {string} label
 * @param {number} value
 * @param {(v: number) => void} onChange
 * @param {{min?: number, max?: number, step?: number, width?: string, title?: string}} [o]
 */
export function numberField(label, value, onChange, o = {}) {
  const input = /** @type {HTMLInputElement} */ (h('input', {
    type: 'number', class: 'num', value: String(value), min: o.min ?? null, max: o.max ?? null, step: o.step ?? 'any',
    style: o.width ? `width:${o.width}` : null, 'aria-label': label, title: o.title || null,
  }));
  input.addEventListener('change', () => {
    const v = Number(input.value);
    if (Number.isFinite(v)) onChange(v);
  });
  return h('label', { class: 'field' }, h('span', { class: 'field-label' }, label), input);
}

/** Legend row. @param {Array<{label: string, color: string, shape?: string}>} items */
export function legend(items) {
  return h('div', { class: 'legend' }, items.map((i) => h('span', { class: 'legend-item' },
    h('span', { class: `legend-swatch ${i.shape || ''}`, style: `background:${i.shape === 'outline' ? 'transparent' : i.color};border-color:${i.color}` }), i.label)));
}

/** Simple HTML table (small data). @param {string[]} head @param {Array<Array<any>>} rows @param {{cls?: string}} [o] */
export function simpleTable(head, rows, o = {}) {
  return h('table', { class: `tbl ${o.cls || ''}` },
    h('thead', null, h('tr', null, head.map((x) => h('th', null, x)))),
    h('tbody', null, rows.map((r) => h('tr', null, r.map((c) => h('td', null, c instanceof Node ? c : c === null || c === undefined ? '—' : String(c)))))));
}
