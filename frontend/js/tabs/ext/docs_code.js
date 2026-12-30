// @ts-check
/** Colours for the code blocks of our documents: comments, strings, keywords, numbers. The text itself never changes. */
import { h } from '../../core/util.js';

const WORDS = /** @type {Record<string, string>} */ ({
  python: 'and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield match case self',
  shell: 'if then else elif fi for in do done while until case esac function return export local source set unset cd echo exit',
  js: 'const let var function return if else for while of in new class extends import export from default async await try catch finally throw typeof null undefined true false this',
  yaml: 'true false null yes no on off',
  json: 'true false null',
  sql: 'select from where and or not in as join left right inner on group by order having limit with union count sum avg min max case when then else end is null desc asc distinct over partition',
});
const LANG = /** @type {Record<string, string>} */ ({ py: 'python', python: 'python', sh: 'shell', bash: 'shell', shell: 'shell', powershell: 'shell', console: 'shell', js: 'js', javascript: 'js', ts: 'js', typescript: 'js', yaml: 'yaml', yml: 'yaml', json: 'json', jsonc: 'json', sql: 'sql' });
const COMMENT = /** @type {Record<string, string>} */ ({ python: '#[^\\n]*', shell: '(?<![^\\s])#[^\\n]*', yaml: '(?<![^\\s])#[^\\n]*', js: '\\/\\/[^\\n]*|\\/\\*[\\s\\S]*?\\*\\/', json: '(?<![:"\\w])\\/\\/[^\\n]*', sql: '--[^\\n]*' });
const MAX = 40_000;       // characters; a longer block stays plain

/** @param {string} text @param {string} lang as written after the fence @returns {(Node | string)[]} */
export function colourCode(text, lang) {
  const kind = LANG[lang];
  if (!kind || text.length > MAX) return [text];
  const strings = kind === 'python' ? '"""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\'|"(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\'' : `"(?:\\\\.|[^"\\\\\\n])*"|'(?:\\\\.|[^'\\\\\\n])*'${kind === 'js' ? '|`(?:\\\\.|[^`\\\\])*`' : ''}`;
  const name = kind === 'yaml' ? '^[ \\t-]*[\\w./-]+(?=:(?:\\s|$))' : kind === 'shell' ? '\\$\\{?\\w+\\}?|(?<=\\s)--?[A-Za-z][\\w-]*|^[ \\t]*[A-Z_][A-Z0-9_]*(?==)' : '(?!)';
  const token = new RegExp(`(?<comment>${COMMENT[kind]})|(?<string>${strings})|(?<name>${name})|(?<number>(?<![\\w.])\\d[\\d_]*(?:\\.\\d+)?(?:e[+-]?\\d+)?(?![\\w.]))|(?<word>(?<![\\w.$-])(?:${WORDS[kind].split(' ').join('|')})(?![\\w-]))`, `gm${kind === 'sql' ? 'i' : ''}`);
  /** @type {(Node | string)[]} */ const out = [];
  let from = 0;
  for (const m of text.matchAll(token)) {
    if (!m[0]) continue;
    if (m.index > from) out.push(text.slice(from, m.index));
    const key = Object.entries(m.groups || {}).find(([, v]) => v !== undefined)?.[0];
    out.push(h('span', { class: `code-${key}` }, m[0]));
    from = m.index + m[0].length;
  }
  if (from < text.length) out.push(text.slice(from));
  return out;
}
