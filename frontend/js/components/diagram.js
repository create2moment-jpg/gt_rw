// @ts-check
/**
 * Diagrams of our documents (Mermaid text) as SVG in the colours of the workbench, with a large view to zoom.
 * The library (frontend/vendor/mermaid) is loaded with the first diagram, from this server; nothing leaves the machine.
 * It runs in its "strict" mode: labels are cleaned, links and scripts of a diagram do nothing.
 */
import { h, clear } from '../core/util.js';

const LIBRARY = new URL('../../vendor/mermaid/mermaid.min.js', import.meta.url).href;
const ZOOM = { min: 0.25, max: 6, step: 1.25 };

/** @type {Promise<any> | null} */ let library = null;
/** @type {Promise<any>} */ let queue = Promise.resolve();    // the library draws one diagram at a time
let count = 0;

function load() {
  library ??= new Promise((resolve, reject) => {
    const fail = (/** @type {string} */ why) => { library = null; reject(new Error(why)); };
    document.head.append(h('script', { src: LIBRARY, onload: () => { const m = /** @type {any} */ (globalThis).mermaid; if (m) resolve(m); else fail('The diagram library did not start'); },
      onerror: () => fail('The diagram library could not be loaded') }));
  });
  return library;
}

/** Is this part of the page dark? A part may have a theme of its own (Docs tab). @param {Element} el */
export function isDark(el) {
  const own = el.isConnected ? getComputedStyle(el).colorScheme : '';
  return /dark/.test(own) || (!/light/.test(own) && document.documentElement.dataset.theme !== 'light');
}

/** The colours at this place of the page as the library wants them. @param {Element} at */
function theme(at) {
  const css = getComputedStyle(at.isConnected ? at : document.documentElement);
  const dark = isDark(at);
  /** The library stops at an empty colour, so a page without our tokens gets a default. @type {Record<string, string>} */
  const missing = { '--text': dark ? '#f5f5f7' : '#1d1d1f', '--accent': '#0a84ff', '--bg': dark ? '#1c1c1e' : '#f5f5f7', '--warn': '#c77c00', '--font-ui': 'sans-serif' };
  const v = (/** @type {string} */ name) => css.getPropertyValue(name).trim() || missing[name];
  const [box, group, line] = dark ? ['#24384f', '#262629', '#8e8e93'] : ['#e6f1ff', '#f6f6f9', '#7c7c82'];
  const text = v('--text'), accent = v('--accent');
  return {
    startOnLoad: false, securityLevel: 'strict', suppressErrorRendering: true, theme: 'base', fontFamily: v('--font-ui'),
    flowchart: { curve: 'basis', padding: 14, nodeSpacing: 36, rankSpacing: 44 },
    themeVariables: {
      darkMode: dark, fontFamily: v('--font-ui'), fontSize: '14px', background: v('--bg'), textColor: text, lineColor: line, titleColor: text,
      primaryColor: box, primaryTextColor: text, primaryBorderColor: accent, secondaryColor: group, secondaryTextColor: text, tertiaryColor: group, tertiaryTextColor: text,
      clusterBkg: group, clusterBorder: dark ? '#48484a' : '#d1d1d6', edgeLabelBackground: v('--bg'),
      noteBkgColor: dark ? '#46391c' : '#fff4d6', noteTextColor: text, noteBorderColor: v('--warn'),
      actorBkg: box, actorBorder: accent, actorTextColor: text, signalColor: line, signalTextColor: text, labelBoxBkgColor: group, labelTextColor: text, loopTextColor: text,
      sectionBkgColor: group, altSectionBkgColor: v('--bg'), sectionBkgColor2: group, taskBkgColor: box, taskBorderColor: accent, taskTextColor: text, taskTextOutsideColor: text, taskTextDarkColor: text, gridColor: line,
    },
  };
}

/** Mermaid text -> SVG. Rejects with the reason when the text is not a valid diagram. @param {string} text @param {Element} [at] where it will stand: its colours @returns {Promise<SVGSVGElement>} */
export function drawDiagram(text, at = document.documentElement) {
  const run = async () => {
    const m = await load();
    m.initialize(theme(at));
    const id = `diagram-${++count}`;
    try {
      const { svg } = await m.render(id, text);
      const el = /** @type {SVGSVGElement | null} */ (new DOMParser().parseFromString(svg, 'text/html').querySelector('svg'));
      if (!el) throw new Error('The diagram is empty');
      return document.adoptNode(el);
    } finally { document.getElementById(`d${id}`)?.remove(); }    // what the library leaves behind after an error
  };
  const mine = queue.then(run);
  queue = mine.catch(() => {});
  return mine;
}

const TALL = 0.7;         // of the window: a tall diagram is made smaller to fit, as long as it stays readable
const READABLE = 0.75;    // a diagram is not made smaller than this; beyond, the card scrolls sideways

/** The same flowchart in the other direction (left to right <-> top down), or '' for other diagrams. @param {string} text */
export function turned(text) {
  const m = /^(\s*(?:flowchart|graph)\s+)(LR|RL|TB|TD|BT)\b/.exec(text);
  return m ? m[1] + (/[LR]{2}/.test(m[2]) ? 'TD' : 'LR') + text.slice(m[0].length) : '';
}

/** Draws for a given width: a flowchart that would become too small to read is laid out in the other direction when that fits better.
 * @param {string} text @param {number} width @param {Element} [at] @returns {Promise<SVGSVGElement>} */
export async function drawToFit(text, width, at) {
  const svg = await drawDiagram(text, at);
  const w = svg.viewBox.baseVal.width;
  const other = width > 0 && w * READABLE > width ? turned(text) : '';
  const alt = other ? await drawDiagram(other, at).catch(() => null) : null;
  const best = alt && alt.viewBox.baseVal.width < w * 0.8 ? alt : svg;
  const box = best.viewBox.baseVal;
  const scale = Math.min(1, Math.max(READABLE, (globalThis.innerHeight * TALL) / box.height));
  best.style.minWidth = `${Math.round(box.width * READABLE)}px`;
  best.style.maxWidth = `${Math.round(box.width * scale)}px`;
  return best;
}

/** A diagram or picture over the whole window: buttons, Ctrl + wheel or + / - zoom, drag moves, Esc closes.
 * @param {SVGSVGElement | HTMLImageElement} node @param {{label?: string, tools?: Node[], host?: Element}} [o] what it is, more buttons, and the part of the page whose colours it takes */
export function openLarge(node, { label = 'Diagram', tools = [], host = document.body } = {}) {
  const back = /** @type {HTMLElement | null} */ (document.activeElement);
  const copy = /** @type {SVGSVGElement | HTMLImageElement} */ (node.cloneNode(true));
  const box = node instanceof HTMLImageElement ? { width: node.naturalWidth, height: node.naturalHeight } : node.viewBox.baseVal;
  const size = { w: box?.width || node.clientWidth || 800, h: box?.height || node.clientHeight || 600 };
  const stage = h('div', { class: 'diagram-stage', tabindex: '0', 'aria-label': `${label}, drag to move` }, copy);
  const level = h('output', { class: 'diagram-level' });
  let scale = 1;
  /** @param {number} next @param {{x: number, y: number}} [at] the point of the stage that stays in place */
  const zoom = (next, at = { x: stage.clientWidth / 2, y: stage.clientHeight / 2 }) => {
    const before = scale;
    scale = Math.min(ZOOM.max, Math.max(ZOOM.min, next));
    const x = (stage.scrollLeft + at.x) * (scale / before) - at.x, y = (stage.scrollTop + at.y) * (scale / before) - at.y;
    copy.style.cssText = `min-width:0;max-width:none;width:${size.w * scale}px;height:${size.h * scale}px`;
    level.textContent = `${Math.round(scale * 100)} %`;
    stage.scrollTo(x, y);
  };
  const fit = () => zoom(Math.min((stage.clientWidth - 48) / size.w, (stage.clientHeight - 48) / size.h, 2));
  /** @param {string} label @param {string} name @param {() => void} fn */
  const button = (label, name, fn) => h('button', { type: 'button', class: 'btn btn-sm', 'aria-label': name, title: name, onclick: fn }, label);
  const dialog = /** @type {HTMLDialogElement} */ (h('dialog', { class: 'diagram-large', 'aria-label': label },
    h('div', { class: 'diagram-tools' }, button('−', 'Smaller', () => zoom(scale / ZOOM.step)), level, button('+', 'Larger', () => zoom(scale * ZOOM.step)), button('Fit', 'Fit to the window', fit),
      h('span', { class: 'grow' }), tools, button('Close', 'Close (Esc)', () => dialog.close())), stage));
  stage.addEventListener('wheel', (e) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const r = stage.getBoundingClientRect();
    zoom(scale * (e.deltaY < 0 ? 1.12 : 1 / 1.12), { x: e.clientX - r.left, y: e.clientY - r.top });
  }, { passive: false });
  stage.addEventListener('pointerdown', (e) => { if (e.button === 0) { stage.setPointerCapture(e.pointerId); e.preventDefault(); stage.focus(); } });
  stage.addEventListener('pointermove', (e) => { if (stage.hasPointerCapture(e.pointerId)) stage.scrollBy(-e.movementX, -e.movementY); });
  dialog.addEventListener('keydown', (e) => {
    e.stopPropagation();                     // the shortcuts of the workbench stay out of the dialog
    if (e.key === '+' || e.key === '=') zoom(scale * ZOOM.step); else if (e.key === '-') zoom(scale / ZOOM.step); else if (e.key === '0') fit();
  });
  dialog.addEventListener('close', () => { dialog.remove(); back?.focus?.({ preventScroll: true }); });
  host.append(dialog);
  dialog.showModal();
  fit();
  stage.focus();
  return dialog;
}

/**
 * A diagram in a document: drawn when `draw` is called, its source one click away. When it cannot be drawn, the source shows with the reason.
 * @param {string} text @param {(text: string) => void} copy @param {string} [name] the section it belongs to
 * @param {Element} [host] of the large view @returns {{el: HTMLElement, draw: () => Promise<void>}}
 */
export function diagramCard(text, copy, name = '', host = undefined) {
  const view = h('div', { class: 'diagram-view' }, h('div', { class: 'diagram-wait', role: 'status' }, 'Drawing the diagram…'));
  const source = h('pre', { tabindex: '0', hidden: true }, h('code', null, text));
  const title = h('span', null, name || 'Diagram');
  /** @type {SVGSVGElement | null} */ let svg = null;
  let turn = 0;
  const large = h('button', { type: 'button', class: 'btn btn-sm', disabled: true, onclick: () => { if (svg) openLarge(svg, { host }); } }, 'Enlarge');
  const toggle = h('button', { type: 'button', class: 'btn btn-sm', 'aria-pressed': 'false', onclick: () => show(source.hidden) }, 'Source');
  /** @param {boolean} on */
  function show(on) { source.hidden = !on; view.hidden = on; toggle.setAttribute('aria-pressed', String(on)); }
  const el = h('figure', { class: 'docs-diagram' }, h('div', { class: 'docs-code-bar' }, title, h('span', { class: 'grow' }), large, toggle,
    h('button', { type: 'button', class: 'btn btn-sm', onclick: () => copy(text) }, 'Copy')), view, source);
  return { el, draw: async () => {
    const mine = ++turn;
    try {
      const drawn = await drawToFit(text, el.clientWidth - 40, el);
      if (mine !== turn) return;                // a newer drawing is on its way
      svg = drawn;
      svg.setAttribute('role', 'img');
      if (!svg.hasAttribute('aria-labelledby')) svg.setAttribute('aria-label', 'Diagram; its text is under Source');
      clear(view).append(svg);
      large.removeAttribute('disabled');
    } catch (e) {
      if (mine !== turn) return;
      title.textContent = `Diagram, shown as source: ${String(/** @type {any} */ (e)?.message || e).split('\n')[0]}`;
      show(true);
      toggle.hidden = true;
    }
  } };
}
