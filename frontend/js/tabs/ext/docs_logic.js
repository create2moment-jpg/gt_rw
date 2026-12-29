// @ts-check
/** Pure logic of the Docs tab (docs.js): where a link leads, the folder tree, the start page. No DOM, no network. */

/** @typedef {{path: string, title: string, modified: number}} Doc */
/** @typedef {{name: string, path: string, docs: Doc[], folders: Folder[]}} Folder */

/** The start page, best first. A page that is not in this workspace is left out. */
export const START = [
  { path: 'docs/improvement_plans/CONCERNS.md', title: 'Concerns to check', text: 'Every doubt about data, model and evaluation, one by one: how to check it, what then' },
  { path: 'docs/improvement_plans/GT_ROUTE.md', title: 'Improve the GT model', text: 'Check the data, measure, build, train, accept, with a prompt for each step' },
  { path: 'docs/dataset_checks/README.md', title: 'Dataset checks', text: 'Checks to run over the full dataset' },
  { path: 'docs/improvement_plans/README.md', title: 'All improvement plans', text: 'Models, evaluation, debugging, and every brainstorm' },
  { path: 'features/README.md', title: 'What the workbench can do', text: 'One page per feature' },
  { path: 'commands/README.md', title: 'Commands', text: 'What each command does and its options' },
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
