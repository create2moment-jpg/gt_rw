// @ts-check
/** Pure logic of the Docs tab (docs.js): where a link leads, the folder tree, the start page. No DOM, no network. */

/** @typedef {{path: string, title: string, modified: number}} Doc */
/** @typedef {{name: string, path: string, docs: Doc[], folders: Folder[]}} Folder */

/** The start page: the questions people come with. A page that is not in this workspace is left out. */
export const START = [
  { question: 'What do I check next?', pages: [
    { path: 'docs/improvement_plans/CONCERNS.md', title: 'Concerns, one by one', text: 'Every doubt about data, model and evaluation: how to check it, what then' },
    { path: 'docs/dataset_checks/README.md', title: 'Dataset checks', text: 'Checks to run over the full dataset' },
  ] },
  { question: 'What do I build or train next?', pages: [
    { path: 'docs/improvement_plans/GT_ROUTE.md', title: 'Improve the GT model', text: 'Check, measure, build, train, accept, with a prompt for each step' },
    { path: 'docs/improvement_plans/gt_full_power/DESIGN.md', title: 'GT at full power', text: 'The design beyond today\'s model, with its roadmap' },
    { path: 'docs/improvement_plans/README.md', title: 'All improvement plans', text: 'Models, evaluation, debugging, and every brainstorm' },
  ] },
  { question: 'How does the GT model work?', pages: [
    { path: 'docs/ground_truth/01_architecture_overview.md', title: 'Architecture', text: 'Sensors, queries, memory and output in one picture' },
    { path: 'docs/ground_truth/04_query_lifecycle.md', title: 'Life of a query', text: 'From birth to track to death' },
    { path: 'docs/ground_truth/11_findings.md', title: 'Findings', text: 'Every issue found in the code, ranked' },
  ] },
  { question: 'How do I use the workbench?', pages: [
    { path: 'features/README.md', title: 'What it can do', text: 'One page per feature' },
    { path: 'commands/README.md', title: 'Commands', text: 'What each command does and its options' },
  ] },
];

/** "path#anchor" -> its parts. @param {string} doc */
export function splitDoc(doc) {
  const at = doc.indexOf('#');
  return at < 0 ? { path: doc, anchor: '' } : { path: doc.slice(0, at), anchor: doc.slice(at + 1) };
}

/** @param {string} s */
function decode(s) {
  try { return decodeURIComponent(s); } catch { return s; }
}

/**
 * Where a link in document `from` leads: another document (with anchor), a web page, or a file this tab does not show.
 * A link to a folder opens its README. @param {string} from @param {string} href @param {Set<string>} known paths of all documents
 * @returns {{kind: 'doc' | 'web' | 'file', target: string}}
 */
export function resolveLink(from, href, known) {
  if (/^https?:\/\//i.test(href)) return { kind: 'web', target: href };
  if (/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith('//')) return { kind: 'file', target: href };
  const { path, anchor } = splitDoc(decode(href));
  if (!path) return { kind: 'doc', target: `${from}#${anchor}` };
  const parts = path.startsWith('/') ? [] : from.split('/').slice(0, -1);
  for (const p of path.split('/')) {
    if (p === '..') { if (!parts.length) return { kind: 'file', target: path }; parts.pop(); } else if (p && p !== '.') parts.push(p);
  }
  const full = parts.join('/');
  const hit = [full, full ? `${full}/README.md` : 'README.md'].find((x) => known.has(x));
  return hit ? { kind: 'doc', target: anchor ? `${hit}#${anchor}` : hit } : { kind: 'file', target: full };
}

/** Folders first level by level, README before the other pages of a folder. @param {Doc[]} docs @returns {Folder} */
export function tree(docs) {
  /** @type {Folder} */ const root = { name: '', path: '', docs: [], folders: [] };
  for (const d of docs) {
    let at = root;
    for (const name of d.path.split('/').slice(0, -1)) {
      let next = at.folders.find((f) => f.name === name);
      if (!next) at.folders.push(next = { name, path: at.path ? `${at.path}/${name}` : name, docs: [], folders: [] });
      at = next;
    }
    at.docs.push(d);
  }
  const readme = (/** @type {Doc} */ d) => (/(^|\/)README\.md$/i.test(d.path) ? 0 : 1);
  const sort = (/** @type {Folder} */ f) => { f.docs.sort((a, b) => readme(a) - readme(b)); f.folders.forEach(sort); };
  sort(root);
  return root;
}

/** The newest documents. @param {Doc[]} docs @param {number} [n] */
export function newest(docs, n = 8) {
  return [...docs].sort((a, b) => b.modified - a.modified || a.path.localeCompare(b.path)).slice(0, n);
}

/** @param {string} name */
export function folderLabel(name) {
  const s = name.replace(/_/g, ' ').replace(/\bgt\b/g, 'GT');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** The folders above a document, as labels. @param {string} path */
export function crumbs(path) {
  const up = path.split('/').slice(0, -1);
  return up.length ? up.map(folderLabel) : ['Workspace'];
}

/** The documents before and after this one in its folder, in the order of the tree. @param {Folder} root @param {string} path @returns {{before: Doc | null, after: Doc | null}} */
export function neighbours(root, path) {
  let at = root;
  for (const name of path.split('/').slice(0, -1)) {
    const next = at.folders.find((f) => f.name === name);
    if (!next) return { before: null, after: null };
    at = next;
  }
  const i = at.docs.findIndex((d) => d.path === path);
  return { before: at.docs[i - 1] || null, after: (i >= 0 && at.docs[i + 1]) || null };
}

/** A title for the narrow list: a long tail after ":" or in brackets is left to the tooltip. @param {string} title */
export function shortTitle(title) {
  const cut = title.replace(/\s*[(:].*$/, '');
  return title.length > 34 && cut.length >= 8 ? cut : title;
}

const ID = /(?<![\w/#-])(?:[A-Z]{1,4}-\d{1,3}|[A-Z]\d{1,2})(?![\w-]|\.\d)/g;

/** Ids of headings like "### D3 Crowded frames" -> their anchor. Short ids mean something only on their own page.
 * @param {string} text @param {(heading: string) => string} slug @returns {Map<string, string>} */
export function ownIds(text, slug) {
  /** @type {Map<string, string>} */ const out = new Map();
  for (const m of text.replace(/^(```|~~~)[\s\S]*?^\1/gm, '').matchAll(/^#{2,4} +(([A-Z]\d{1,2}|[A-Z]{1,4}-\d{1,3})\b.*)$/gm)) if (!out.has(m[2])) out.set(m[2], slug(m[1]));
  return out;
}

/** Text split at the ids that lead somewhere. @param {string} text @param {(id: string) => string | undefined} target @returns {(string | {id: string, doc: string})[]} */
export function splitIds(text, target) {
  /** @type {(string | {id: string, doc: string})[]} */ const out = [];
  let from = 0;
  for (const m of text.matchAll(ID)) {
    const doc = target(m[0]);
    if (!doc) continue;
    if (m.index > from) out.push(text.slice(from, m.index));
    out.push({ id: m[0], doc });
    from = m.index + m[0].length;
  }
  if (from < text.length) out.push(text.slice(from));
  return out;
}

/** The colour group of a state. A word nobody knows is neutral, never hidden. @param {string} text */
export function stateTone(text) {
  const s = text.toLowerCase();
  if (/\b(not|no|waits?|waiting|blocked|partial)\b/.test(s)) return 'wait';
  if (/\b(done|fixed|cleared|accepted|built|passed)\b/.test(s)) return 'good';
  if (/\bconfirmed\b/.test(s)) return 'found';
  if (/\bready\b/.test(s)) return 'ready';
  return 'plain';
}

/** The heading above each diagram, in order: its name on the page. @param {string} text @returns {string[]} */
export function diagramNames(text) {
  /** @type {string[]} */ const out = [];
  let head = '', fence = '';
  for (const line of text.split('\n')) {
    const f = /^\s*(```|~~~)\s*(\w*)/.exec(line);
    if (f) { if (fence) fence = ''; else { fence = f[1]; if (f[2] === 'mermaid') out.push(head); } } else if (!fence) head = /^#{2,4}\s+(.*?)\s*$/.exec(line)?.[1].replace(/[`*]/g, '') || head;
  }
  return out;
}
