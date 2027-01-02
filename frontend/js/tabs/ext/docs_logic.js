// @ts-check
/** Pure logic of the Docs tab (docs.js): where a link leads, the folder tree, the start page. No DOM, no network. */

/** @typedef {{path: string, title: string, modified: number}} Doc */
/** @typedef {{name: string, path: string, docs: Doc[], folders: Folder[]}} Folder */

/** The start page: the questions people come with. A page that is not in this workspace is left out. */
export const START = [
  { question: 'What is happening?', pages: [
    { path: 'docs/OVERVIEW.md', title: 'Overview', text: 'What is being built, what waits for you, what comes next' },
  ] },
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

/** What has no shelf, and everything whose name starts with "_". Closed in the index. */
export const NOTES = 'Working notes';

/**
 * The index by subject. A rule is the beginning of a path; the longest one wins, so a part of a folder can stand on another shelf.
 * Pages of the first rule stand directly on the shelf, other folders become a group of it.
 */
export const SHELVES = [
  { title: 'Improve the GT model', rules: ['docs/improvement_plans/', 'docs/research/ROADMAP.md'] },
  { title: 'How the GT model works', rules: ['docs/ground_truth/', 'docs/design_study/', 'docs/sensors/', 'docs/research/loss_'] },
  { title: 'Checks on data and results', rules: ['docs/dataset_checks/', 'scenario_study/', 'docs/research/evaluation_'] },
  { title: 'Online model (1v5r)', rules: ['docs/online_1v5r/', 'docs/model_improvement/', 'docs/design_study/1v5r/', 'docs/improvement_plans/configs/1v5r_release/', 'docs/improvement_plans/literature/1v5r_'] },
  { title: 'Use the workbench', rules: ['features/', 'README.md'] },
  { title: 'Run on the machine', rules: ['docs/runbooks/', 'commands/', 'features/remote_access.md', 'features/hardware_profiles.md', 'features/resource_management.md'] },
  { title: 'How the tool is built', rules: ['docs/architecture/', 'docs/decisions/', 'modules/', 'integration_package/', 'docs/runbooks/WRITE_', 'docs/runbooks/AGENTS_', 'docs/KNOWLEDGE_INDEX.md', 'AGENTS.md', 'PROJECT_RULES.md'] },
  { title: NOTES, rules: ['', 'docs/ground_truth/00_', 'docs/ground_truth/PHASE1_', 'docs/online_1v5r/00_', 'docs/improvement_plans/brainstorms/', 'docs/improvement_plans/gt_full_power/BRIEF', 'docs/improvement_plans/gt_full_power/REVIEW',
    'docs/improvement_plans/gt_full_power/studies/', 'integration_package/changesets/'] },
];

/** The shelf of a document and its groups there. @param {string} path @returns {{title: string, groups: string[]}} */
export function shelfOf(path) {
  const own = path.split('/').some((x) => x.startsWith('_'));
  let best = { title: NOTES, rule: '', first: true };
  if (!own) for (const s of SHELVES) s.rules.forEach((rule, i) => { if (path.startsWith(rule) && rule.length > best.rule.length) best = { title: s.title, rule, first: i === 0 }; });
  const dirs = path.split('/').slice(0, -1);
  if (best.title === NOTES) return { title: NOTES, groups: dirs[0] === 'docs' && dirs.length > 1 ? dirs.slice(1) : dirs };
  const base = best.rule.split('/').slice(0, -1);                       // the folder of the rule
  const inside = dirs.slice(base.length);
  return { title: best.title, groups: best.first || !best.rule.endsWith('/') ? inside : [base[base.length - 1], ...inside] };
}

/** @param {Doc} d */
const isReadme = (d) => /(^|\/)README\.md$/i.test(d.path);

/** One folder tree for every shelf that has documents, README before the other pages of a folder. `path` of a folder names it uniquely. @param {Doc[]} docs @returns {Folder[]} */
export function shelves(docs) {
  /** @type {Folder[]} */ const all = SHELVES.map((s) => ({ name: s.title, path: s.title, docs: [], folders: [] }));
  for (const d of docs) {
    const { title, groups } = shelfOf(d.path);
    let at = /** @type {Folder} */ (all.find((s) => s.name === title));
    for (const name of groups) {
      let next = at.folders.find((f) => f.name === name);
      if (!next) at.folders.push(next = { name, path: `${at.path}/${name}`, docs: [], folders: [] });
      at = next;
    }
    at.docs.push(d);
  }
  const sort = (/** @type {Folder} */ f) => { f.docs.sort((a, b) => Number(isReadme(b)) - Number(isReadme(a))); f.folders.forEach(sort); };
  all.forEach(sort);
  return all.filter((s) => s.docs.length || s.folders.length);
}

/** The documents of a shelf in the order of the index. @param {Folder} f @returns {Doc[]} */
export const flat = (f) => [...f.docs, ...f.folders.flatMap(flat)];

/** The newest documents. @param {Doc[]} docs @param {number} [n] */
export function newest(docs, n = 8) {
  return [...docs].sort((a, b) => b.modified - a.modified || a.path.localeCompare(b.path)).slice(0, n);
}

/** @param {string} name */
export function folderLabel(name) {
  const s = name.replace(/_/g, ' ').replace(/\bgt\b/g, 'GT');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

/** Where a document stands in the index, as labels. @param {string} path */
export function crumbs(path) {
  const { title, groups } = shelfOf(path);
  return [title, ...groups.map(folderLabel)];
}

/** The documents before and after this one on its shelf. @param {Folder[]} all @param {string} path @returns {{before: Doc | null, after: Doc | null}} */
export function neighbours(all, path) {
  for (const list of all.map(flat)) {
    const i = list.findIndex((d) => d.path === path);
    if (i >= 0) return { before: list[i - 1] || null, after: list[i + 1] || null };
  }
  return { before: null, after: null };
}

/** The document a file name in the text means: beside this page, from the root of the workspace, or the only one of that name. @param {string} from @param {string} name @param {Set<string>} known */
export function namedDoc(from, name, known) {
  if (!/^[\w./-]+\.md$/.test(name)) return '';
  const near = resolveLink(from, name, known);
  if (near.kind === 'doc') return near.target === from ? '' : near.target;
  if (known.has(name)) return name === from ? '' : name;
  if (name.includes('/')) return '';
  const same = [...known].filter((p) => p.endsWith(`/${name}`));
  return same.length === 1 && same[0] !== from ? same[0] : '';
}

/** Number and text of a page in the index; the number comes from its file name. @param {Doc} d */
export function entryOf(d) {
  const no = /(?:^|\/)(\d{2})_[^/]*$/.exec(d.path)?.[1] || '';
  return { no, text: shortTitle(d.title.replace(/^\d{2}[ .:-]+/, '')) };
}

/** A first paragraph that says when, who or in which state is not an opening line. @param {string} text */
export function isOpening(text) {
  return text.length >= 40 && text.length <= 420 && !/^[\p{L}][\p{L} /()-]{1,28}(?:\([^)]*\))?:/u.test(text) && !/^(status|state|date|updated|audience|applies|version|branch|written|created)\b/i.test(text);
}

/** Sections get numbers only when none has its own. @param {string[]} titles of the level 2 headings */
export function needsNumbers(titles) {
  return titles.length >= 3 && !titles.some((t) => /^(?:\d|[A-Z]{1,4}-?\d|(?:step|phase|part|stage|week|day|appendix)\b)/i.test(t));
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
