// @ts-check
/**
 * Markdown -> DOM, for our own documents (tabs/ext/docs.js): headings, paragraphs, nested lists, tasks, tables, quotes, code blocks, links,
 * emphasis, rules. Builds nodes and never sets innerHTML, so nothing in a document can run; HTML tags other than <br> and <a id> show as text.
 * Code blocks go through `code`, where the Docs tab draws diagrams (components/diagram.js). Formulas show as their source.
 */
import { h } from '../core/util.js';

/** @typedef {{level: number, text: string, slug: string, el: HTMLElement}} Heading */
/** @typedef {{link?: (href: string, label: Node[]) => Node, code?: (text: string, lang: string) => Node, text?: (s: string) => Node[], inlineCode?: (s: string) => Node | null, image?: (src: string, alt: string, caption: Node[]) => Node}} Options */

const FENCE = /^(\s*)(```+|~~~+)\s*([^\s`]*)[^`]*$/;
const HEADING = /^ {0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$/;
const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
const ITEM = /^(\s*)([-*+]|\d{1,9}[.)])(\s+)(.*)$/;
const DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;
const NOTE = /^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$/;
const ROW_ID = /^[A-Z]{1,4}-\d{1,3}$/;            // "| F-98 | ...": the row is a target, #f-98
const PICTURE = /^!\[([^\]]*)\]\(([^)\s]+)\)$/;              // a paragraph that is only a picture
const CAPTION = /^([*_])(?![*_\s])((?:(?!\1).|\1\1)*[^*_\s])\1$/s;        // the paragraph after it, when it is one emphasis from end to end
const MAX_DEPTH = 12;

/** The anchor GitHub gives a heading. @param {string} text */
export function slugOf(text) {
  return text.trim().toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').replace(/\s/g, '-');
}

/** The cells of one table row. `\|` is a bar inside a cell. @param {string} line @returns {string[]} */
export function cells(line) {
  const out = [''];
  const s = line.trim().replace(/^\|/, '');
  for (let i = 0; i < s.length; i++) {
    if (s[i] === '\\' && s[i + 1] === '|') { out[out.length - 1] += '|'; i++; } else if (s[i] === '|') out.push('');
    else out[out.length - 1] += s[i];
  }
  if (out.length > 1 && !out[out.length - 1].trim()) out.pop();
  return out.map((c) => c.trim());
}

/** The index of the bracket that closes the one at `at`, or -1. @param {string} s @param {number} at @param {string} open @param {string} close */
function closing(s, at, open, close) {
  let depth = 0;
  for (let i = at; i < s.length; i++) {
    if (s[i] === '\\') i++;
    else if (s[i] === open) depth++;
    else if (s[i] === close && --depth === 0) return i;
  }
  return -1;
}

/** Text with emphasis, code, links -> nodes. @param {string} s @param {Options} [o] @param {number} [depth] @returns {Node[]} */
export function inline(s, o = {}, depth = 0) {
  /** @type {Node[]} */ const out = [];
  let text = '';
  const flush = () => { if (text) out.push(...(o.text ? o.text(text) : [document.createTextNode(text)])); text = ''; };
  /** @param {Node} n */
  const push = (n) => { flush(); out.push(n); };
  const link = o.link || ((href, label) => h('a', { href: /^https?:/i.test(href) ? href : null }, label));
  for (let i = 0; i < s.length;) {
    const c = s[i], rest = s.slice(i, i + 2000);
    /** @type {RegExpMatchArray | null} */ let m = null;
    if (c === '\\' && /[!-/:-@[-`{-~]/.test(s[i + 1] || '')) { text += s[i + 1]; i += 2; continue; }
    if (c === '`') {
      const ticks = /^`+/.exec(rest)?.[0] || '`';
      let end = s.indexOf(ticks, i + ticks.length);
      while (end >= 0 && s[end + ticks.length] === '`') { let e = end; while (s[e] === '`') e++; end = s.indexOf(ticks, e); }
      if (end >= 0) {
        const code = s.slice(i + ticks.length, end);
        const said = /^ .*[^ ].* $/.test(code) ? code.slice(1, -1) : code;
        push(o.inlineCode?.(said) || h('code', null, said));
        i = end + ticks.length;
      } else { text += ticks; i += ticks.length; }
      continue;
    }
    if ((c === '[' || (c === '!' && s[i + 1] === '[')) && depth < MAX_DEPTH) {
      const at = c === '!' ? i + 1 : i;
      const end = closing(s, at, '[', ']');
      const stop = end > 0 && s[end + 1] === '(' ? closing(s, end + 1, '(', ')') : -1;
      if (stop > 0) {
        const href = s.slice(end + 2, stop).trim().replace(/\s+["'(].*$/, '').replace(/^<(.*)>$/, '$1');
        const label = inline(s.slice(at + 1, end), c === '!' ? o : { ...o, text: undefined, inlineCode: undefined, link: (_, l) => h('span', null, l) }, depth + 1);
        push(c === '!' ? h('span', { class: 'md-img' }, 'Picture: ', label) : link(href, label));
        i = stop + 1;
        continue;
      }
    }
    if (c === '<') {
      if ((m = /^<br\s*\/?>/i.exec(rest))) { push(h('br')); i += m[0].length; continue; }
      if ((m = /^<a\s+(?:id|name)="([^"]+)"\s*>(?:<\/a>)?/i.exec(rest))) { push(h('span', { 'data-anchor': m[1] })); i += m[0].length; continue; }
      if ((m = /^<(https?:\/\/[^\s<>]+)>/i.exec(rest))) { push(link(m[1], [document.createTextNode(m[1])])); i += m[0].length; continue; }
      if ((m = /^<!--[\s\S]*?-->/.exec(rest)) || (m = /^<\/a>/i.exec(rest))) { i += m[0].length; continue; }
    }
    if (c === 'h' && !/\w/.test(s[i - 1] || '') && (m = /^https?:\/\/[^\s<>|)\]"'`]*[^\s<>|)\]"'`.,;:!?]/i.exec(rest))) {
      push(link(m[0], [document.createTextNode(m[0])]));
      i += m[0].length;
      continue;
    }
    if (c === '$' && (m = /^\$\$?([^$\s](?:[^$]*[^$\s])?)\$\$?(?!\d)/.exec(rest)) && /[\\_^{}=]/.test(m[1])) {
      push(h('code', { class: 'md-math' }, m[1]));
      i += m[0].length;
      continue;
    }
    if ('*_~'.includes(c) && depth < MAX_DEPTH) {
      const word = c === '_' ? '(?!\\w)' : '';
      const e = c === '*' ? '\\*' : c;
      const free = c !== '_' || !/\w/.test(s[i - 1] || '');
      m = free ? new RegExp(`^${e}${e}(?=\\S)([\\s\\S]*?\\S)${e}${e}${word}${c === '*' ? '(?!\\*(?!\\*))' : ''}`).exec(rest) : null;
      const strong = !!m;
      if (!m && free && c !== '~') m = new RegExp(`^${e}(?![\\s${e}])((?:[^${e}]|${e}${e}[^${e}]+${e}${e})*?[^\\s${e}])${e}${word}`).exec(rest);
      if (m) {
        push(h(c === '~' ? 'del' : strong ? 'strong' : 'em', null, inline(m[1], o, depth + 1)));
        i += m[0].length;
        continue;
      }
      const run = /^[*_~]+/.exec(rest)?.[0] || c;
      text += run;
      i += run.length;
      continue;
    }
    text += c;
    i++;
  }
  flush();
  return out;
}

/** @param {string} line @param {string} [next] */
function startsBlock(line, next) {
  return !line.trim() || FENCE.test(line) || HEADING.test(line) || RULE.test(line) || /^\s*>/.test(line) || ITEM.test(line) || (line.includes('|') && !!next && next.includes('|') && DIVIDER.test(next));
}

/** @param {string} s @param {number} n */
const dedent = (s, n) => s.slice(Math.min(n, s.length - s.trimStart().length));

/** @param {string[]} lines @param {Options} o @param {Heading[]} heads @param {number} depth @param {boolean} tight @returns {Node[]} */
function blocks(lines, o, heads, depth, tight = false) {
  /** @type {Node[]} */ const out = [];
  if (depth > MAX_DEPTH) return [h('pre', null, lines.join('\n'))];
  for (let i = 0; i < lines.length;) {
    const line = lines[i];
    /** @type {RegExpExecArray | null} */ let m;
    if (!line.trim()) { i++; continue; }
    if ((m = FENCE.exec(line))) {
      const [, pad, mark, lang] = m;
      const body = [];
      for (i++; i < lines.length && !(lines[i].trim().startsWith(mark) && !lines[i].trim().slice(mark.length).replace(/[`~]/g, '')); i++) body.push(dedent(lines[i], pad.length));
      i++;
      out.push(o.code ? o.code(body.join('\n'), lang.toLowerCase()) : h('pre', null, h('code', null, body.join('\n'))));
      continue;
    }
    if (/^\s*\$\$/.test(line)) {
      const body = [line.trim().slice(2)];
      while (!body[body.length - 1].includes('$$') && i + 1 < lines.length) body.push(lines[++i]);
      const [formula, after] = body.join('\n').split('$$');
      out.push(h('pre', { class: 'md-math' }, formula.trim()));
      i++;
      if (after?.trim()) out.push(h('p', null, inline(after.trim(), o)));
      continue;
    }
    if ((m = HEADING.exec(line))) {
      const el = h(`h${m[1].length}`, { tabindex: '-1' }, inline(m[2], { ...o, text: undefined, inlineCode: undefined }));
      const text = (el.textContent || '').trim();
      const base = slugOf(text);
      let slug = base;
      for (let n = 1; heads.some((x) => x.slug === slug); n++) slug = `${base}-${n}`;
      el.dataset.anchor = slug;
      heads.push({ level: m[1].length, text, slug, el });
      out.push(el);
      i++;
      continue;
    }
    if (RULE.test(line)) { out.push(h('hr')); i++; continue; }
    if (/^\s*>/.test(line)) {
      const body = [];
      while (i < lines.length && lines[i].trim() && (/^\s*>/.test(lines[i]) || !startsBlock(lines[i]))) body.push(lines[i++].replace(/^\s*> ?/, ''));
      const note = NOTE.exec(body[0] || '')?.[1];
      if (note) body.shift();
      out.push(h('blockquote', { class: note ? `md-note ${note.toLowerCase()}` : null }, note ? h('b', null, note.charAt(0) + note.slice(1).toLowerCase()) : null, blocks(body, o, heads, depth + 1)));
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && lines[i + 1].includes('|') && DIVIDER.test(lines[i + 1])) {
      const head = cells(line);
      const align = cells(lines[i + 1]).map((c) => (/^:-+:$/.test(c) ? 'center' : /-:$/.test(c) ? 'right' : null));
      const rows = [];
      for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes('|'); i++) rows.push(cells(lines[i]));
      /** @param {string} tag @param {string[]} row */
      const tr = (tag, row) => {
        const own = tag === 'td' && ROW_ID.test(row[0] || '');           // the row that explains an id does not link to itself
        return h('tr', own ? { 'data-anchor': row[0].toLowerCase(), tabindex: '-1' } : null,
          head.map((_, k) => h(tag, { style: align[k] ? `text-align:${align[k]}` : null }, inline(row[k] || '', own && !k ? { ...o, text: undefined } : o))));
      };
      out.push(h('div', { class: 'md-table', tabindex: '0' }, h('table', null, head.some(Boolean) ? h('thead', null, tr('th', head)) : null, h('tbody', null, rows.map((r) => tr('td', r))))));
      continue;
    }
    if ((m = ITEM.exec(line))) {
      const indent = m[1].length, ordered = /\d/.test(m[2]), kind = m[2].slice(-1);
      /** @type {string[][]} */ const items = [];
      let loose = false, gap = false;
      while (i < lines.length) {
        const l = lines[i], it = ITEM.exec(l);
        if (!l.trim()) { gap = true; i++; continue; }
        const own = items[items.length - 1];
        const lead = l.length - l.trimStart().length;
        if (it && !RULE.test(l) && it[1].length < indent + 2 && it[1].length >= indent && it[2].slice(-1) === kind) {
          if (gap) loose = true;
          const width = it[1].length + it[2].length + Math.min(it[3].length, 4);
          items.push(Object.assign([it[4]], { width }));
        } else if (own && lead >= Math.min(/** @type {any} */ (own).width, indent + 2)) {
          if (gap) { own.push(''); if (!it) loose = true; }
          own.push(dedent(l, /** @type {any} */ (own).width));
        } else if (own && !gap && !startsBlock(l)) own.push(l.trim());
        else break;
        gap = false;
        i++;
      }
      out.push(h(ordered ? 'ol' : 'ul', { start: ordered && parseInt(m[2], 10) !== 1 ? parseInt(m[2], 10) : null }, items.map((body) => {
        const task = /^\[([ xX])\]\s+/.exec(body[0]);
        if (task) body[0] = body[0].slice(task[0].length);
        return h('li', { class: task ? 'md-task' : null },
          task ? h('input', { type: 'checkbox', disabled: true, checked: task[1] !== ' ', 'aria-label': task[1] === ' ' ? 'open' : 'done' }) : null, blocks(body, o, heads, depth + 1, !loose));
      })));
      continue;
    }
    const para = [line.trim()];
    for (i++; i < lines.length && !startsBlock(lines[i], lines[i + 1]); i++) para.push(lines[i].trim());
    const shown = o.image && !tight ? PICTURE.exec(para.join('\n')) : null;
    if (shown && o.image) {
      let k = i;
      while (k < lines.length && !lines[k].trim()) k++;
      const said = [];
      for (; k < lines.length && !startsBlock(lines[k], lines[k + 1]); k++) said.push(lines[k].trim());
      const caption = CAPTION.exec(said.join('\n'));
      if (caption) i = k;
      out.push(o.image(shown[2], shown[1], caption ? inline(caption[2], o) : []));
      continue;
    }
    const nodes = inline(para.join('\n'), o);
    if (tight) out.push(...nodes); else out.push(h('p', null, nodes));
  }
  return out;
}

/** @param {string} text @param {Options} [o] @returns {{nodes: Node[], headings: Heading[]}} */
export function renderMarkdown(text, o = {}) {
  /** @type {Heading[]} */ const headings = [];
  const body = text.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n').replace(/^---\n[\s\S]*?\n---\n/, '').replace(/\t/g, '    ');
  return { nodes: blocks(body.split('\n'), o, headings, 0), headings };
}
