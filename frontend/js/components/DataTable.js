// @ts-check
/**
 * Virtualised data table: sortable columns, search box, keyboard navigation (Up/Down/Home/End,
 * Enter), row selection. Only the visible rows (+ overscan) exist in the DOM, so tens of
 * thousands of rows stay fast.
 */
import { h, clear, debounce } from '../core/util.js';

/**
 * @template R
 * @typedef {Object} Column
 * @property {string} key
 * @property {string} label
 * @property {number | string} [width]     CSS grid track (number = px)
 * @property {'left' | 'right' | 'center'} [align]
 * @property {(row: R) => any} [value]     sort/search value (default row[key])
 * @property {(v: any, row: R) => string} [format]
 * @property {(row: R) => Node | string} [render]
 * @property {string} [title]
 * @property {boolean} [sortable]          default true
 */

/**
 * @template R
 * @typedef {Object} DataTableOptions
 * @property {Column<R>[]} columns
 * @property {number} [rowHeight]
 * @property {(row: R) => any} [getId]
 * @property {(row: R | null) => void} [onSelect]
 * @property {(row: R) => void} [onActivate]  Enter / double-click
 * @property {boolean} [searchable]
 * @property {string} [searchPlaceholder]
 * @property {(row: R, query: string) => boolean} [filter] custom search predicate
 * @property {string} [emptyText]
 * @property {(row: R) => string} [rowClass]
 * @property {{key: string, dir: 1 | -1}} [sort]
 * @property {Node[]} [toolbar]
 * @property {string} [ariaLabel]
 */

/** @template R */
export class DataTable {
  /**
   * @param {HTMLElement} parent
   * @param {DataTableOptions<R>} opts
   */
  constructor(parent, opts) {
    this.opts = { rowHeight: 24, searchable: true, emptyText: 'No rows', ...opts };
    /** @type {R[]} */
    this.rows = [];
    /** @type {R[]} */
    this.view = [];
    /** @type {any} */
    this.selectedId = null;
    this.query = '';
    this.sort = opts.sort || null;
    this.template = opts.columns.map((c) => (typeof c.width === 'number' ? `${c.width}px` : c.width || 'minmax(60px, 1fr)')).join(' ');
    this.search = /** @type {HTMLInputElement} */ (h('input', {
      type: 'search', class: 'input table-search', placeholder: opts.searchPlaceholder || 'Search… (/)',
      'data-search': '1', 'aria-label': 'Filter table rows',
    }));
    this.count = h('span', { class: 'table-count' });
    const doSearch = debounce(() => {
      this.query = this.search.value.trim();
      this._recompute();
    }, 120);
    this.search.addEventListener('input', doSearch);
    this.search.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        this.body.focus();
        this._move(1);
      } else if (e.key === 'Escape') {
        this.search.value = '';
        this.query = '';
        this._recompute();
      }
    });
    this.header = h('div', { class: 'dt-head', role: 'row', style: `grid-template-columns:${this.template}` });
    this.spacer = h('div', { class: 'dt-spacer' });
    this.rowsEl = h('div', { class: 'dt-rows' });
    this.body = h('div', { class: 'dt-body', tabindex: '0', role: 'grid', 'aria-label': opts.ariaLabel || 'Table', 'aria-rowcount': '0' }, this.spacer, this.rowsEl);
    this.root = h('div', { class: 'dt' },
      this.opts.searchable || opts.toolbar ? h('div', { class: 'dt-toolbar' }, this.opts.searchable ? this.search : null, ...(opts.toolbar || []), this.count) : null,
      this.header, this.body);
    parent.appendChild(this.root);
    this._renderHeader();
    this.body.addEventListener('scroll', () => this._renderRows(), { passive: true });
    this.body.addEventListener('keydown', (e) => this._key(e));
    this.body.addEventListener('click', (e) => {
      const el = /** @type {HTMLElement | null} */ (/** @type {HTMLElement} */ (e.target).closest('.dt-row'));
      if (!el) return;
      const i = Number(el.dataset.i);
      this._select(i, false);
    });
    this.body.addEventListener('dblclick', (e) => {
      const el = /** @type {HTMLElement | null} */ (/** @type {HTMLElement} */ (e.target).closest('.dt-row'));
      if (!el || !this.opts.onActivate) return;
      const r = this.view[Number(el.dataset.i)];
      if (r) this.opts.onActivate(r);
    });
    this.ro = new ResizeObserver(() => this._renderRows());
    this.ro.observe(this.body);
  }

  /** @param {R} r */
  _id(r) {
    return this.opts.getId ? this.opts.getId(r) : r;
  }

  /** @param {R[]} rows */
  setRows(rows) {
    this.rows = rows;
    this._recompute();
  }

  /** @param {any} id @param {{scroll?: boolean}} [o] */
  setSelected(id, o = {}) {
    this.selectedId = id;
    if (o.scroll !== false) {
      const i = this.view.findIndex((r) => this._id(r) === id);
      if (i >= 0) this._scrollTo(i);
    }
    this._renderRows();
  }

  /** @param {string} key @param {1 | -1} dir */
  setSort(key, dir) {
    this.sort = { key, dir };
    this._renderHeader();
    this._recompute();
  }

  /** @param {string} q */
  setQuery(q) {
    this.search.value = q;
    this.query = q;
    this._recompute();
  }

  focusSearch() {
    this.search.focus();
    this.search.select();
  }

  destroy() {
    this.ro.disconnect();
    this.root.remove();
  }

  _renderHeader() {
    clear(this.header);
    for (const c of this.opts.columns) {
      const sortable = c.sortable !== false;
      const active = this.sort && this.sort.key === c.key;
      const arrow = active ? (this.sort && this.sort.dir > 0 ? ' ▲' : ' ▼') : '';
      const el = h(sortable ? 'button' : 'div', {
        class: `dt-th ${c.align ? 'al-' + c.align : ''} ${active ? 'sorted' : ''}`, title: c.title || null, role: 'columnheader',
        'aria-sort': active ? (this.sort && this.sort.dir > 0 ? 'ascending' : 'descending') : 'none',
      }, c.label + arrow);
      if (sortable) {
        el.addEventListener('click', () => {
          const dir = this.sort && this.sort.key === c.key ? /** @type {1 | -1} */ (-this.sort.dir) : (c.align === 'right' ? -1 : 1);
          this.setSort(c.key, dir);
        });
      }
      this.header.appendChild(el);
    }
  }

  /** @param {Column<R>} c @param {R} r */
  _value(c, r) {
    return c.value ? c.value(r) : /** @type {any} */ (r)[c.key];
  }

  _recompute() {
    let v = this.rows;
    const q = this.query.toLowerCase();
    if (q) {
      if (this.opts.filter) {
        const f = this.opts.filter;
        v = v.filter((r) => f(r, this.query));
      } else {
        v = v.filter((r) => this.opts.columns.some((c) => {
          const x = this._value(c, r);
          return x !== null && x !== undefined && String(c.format ? c.format(x, r) : x).toLowerCase().includes(q);
        }));
      }
    }
    if (this.sort) {
      const col = this.opts.columns.find((c) => c.key === (this.sort && this.sort.key));
      if (col) {
        const dir = this.sort.dir;
        const keyed = v.map((r) => ({ r, k: this._value(col, r) }));
        keyed.sort((a, b) => {
          const x = a.k, y = b.k;
          if (x === y) return 0;
          if (x === null || x === undefined || (typeof x === 'number' && Number.isNaN(x))) return 1;
          if (y === null || y === undefined || (typeof y === 'number' && Number.isNaN(y))) return -1;
          return (x < y ? -1 : 1) * dir;
        });
        v = keyed.map((x) => x.r);
      }
    }
    this.view = v;
    this.count.textContent = `${v.length}${v.length !== this.rows.length ? ' / ' + this.rows.length : ''}`;
    this.body.setAttribute('aria-rowcount', String(v.length));
    this.spacer.style.height = `${v.length * (this.opts.rowHeight || 24)}px`;
    this._renderRows();
  }

  _renderRows() {
    const rh = this.opts.rowHeight || 24;
    const top = this.body.scrollTop;
    const hgt = this.body.clientHeight || 300;
    const first = Math.max(0, Math.floor(top / rh) - 5);
    const last = Math.min(this.view.length, Math.ceil((top + hgt) / rh) + 5);
    clear(this.rowsEl);
    if (!this.view.length) {
      this.rowsEl.appendChild(h('div', { class: 'dt-empty' }, this.rows.length ? 'No matching rows' : this.opts.emptyText || 'No rows'));
      return;
    }
    const frag = document.createDocumentFragment();
    for (let i = first; i < last; i++) {
      const r = this.view[i];
      const sel = this._id(r) === this.selectedId;
      const row = h('div', {
        class: `dt-row ${sel ? 'selected' : ''} ${this.opts.rowClass ? this.opts.rowClass(r) : ''}`,
        role: 'row', 'aria-selected': sel ? 'true' : 'false', 'aria-rowindex': String(i + 1),
        style: `transform:translateY(${i * rh}px);height:${rh}px;grid-template-columns:${this.template}`,
        dataset: { i: String(i) },
      });
      for (const c of this.opts.columns) {
        let content;
        if (c.render) content = c.render(r);
        else {
          const x = this._value(c, r);
          content = c.format ? c.format(x, r) : x === null || x === undefined ? '—' : String(x);
        }
        row.appendChild(h('div', { class: `dt-td ${c.align ? 'al-' + c.align : ''}`, role: 'gridcell' }, content));
      }
      frag.appendChild(row);
    }
    this.rowsEl.appendChild(frag);
  }

  /** @param {number} i */
  _scrollTo(i) {
    const rh = this.opts.rowHeight || 24;
    const top = this.body.scrollTop;
    const hgt = this.body.clientHeight || 300;
    if (i * rh < top) this.body.scrollTop = i * rh;
    else if ((i + 1) * rh > top + hgt) this.body.scrollTop = (i + 1) * rh - hgt;
  }

  /** @param {number} i @param {boolean} scroll */
  _select(i, scroll) {
    const r = this.view[i];
    if (!r) return;
    this.selectedId = this._id(r);
    if (scroll) this._scrollTo(i);
    this._renderRows();
    if (this.opts.onSelect) this.opts.onSelect(r);
  }

  /** @param {number} delta */
  _move(delta) {
    if (!this.view.length) return;
    let i = this.view.findIndex((r) => this._id(r) === this.selectedId);
    i = i < 0 ? (delta > 0 ? 0 : this.view.length - 1) : Math.max(0, Math.min(this.view.length - 1, i + delta));
    this._select(i, true);
  }

  /** @param {KeyboardEvent} e */
  _key(e) {
    const page = Math.max(1, Math.floor((this.body.clientHeight || 300) / (this.opts.rowHeight || 24)) - 1);
    let handled = true;
    switch (e.key) {
      case 'ArrowDown': this._move(1); break;
      case 'ArrowUp': this._move(-1); break;
      case 'PageDown': this._move(page); break;
      case 'PageUp': this._move(-page); break;
      case 'Home': this._select(0, true); break;
      case 'End': this._select(this.view.length - 1, true); break;
      case 'Enter': {
        const r = this.view.find((x) => this._id(x) === this.selectedId);
        if (r && this.opts.onActivate) this.opts.onActivate(r);
        break;
      }
      default: handled = false;
    }
    if (handled) {
      e.preventDefault();
      e.stopPropagation();
    }
  }
}
