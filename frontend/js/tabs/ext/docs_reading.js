// @ts-check
/**
 * How the Docs tab is set up for reading: the lists beside the page, page width, text size, typeface and theme. One bar of controls that is
 * always in view; the choice is kept in this browser. The host gets the choice as classes, `data-` attributes and CSS variables on `frame`.
 */
import { h } from '../../core/util.js';

const KEY = 'gtwb.docs.reading.2';
const OLD = { reading: 'gtwb.docs.reading.1', wide: 'gtwb.docs.wide' };      // up to v5.381, taken over once
export const WIDTH = { min: 640, max: 3200, step: 20, normal: 1200 };        // 0 = the whole width
export const SIZE = { min: 13, max: 22, step: 0.5, normal: 16 };
export const FACES = /** @type {Record<string, string>} */ ({ sans: 'Sans', serif: 'Serif' });
/** The colours are in docs_style.js, `.docs[data-reading]`. */
export const THEMES = /** @type {Record<string, string>} */ ({ auto: 'Same as the workbench', white: 'White', paper: 'Paper', grey: 'Grey', night: 'Night' });
const LIST = 240, EDGES = 96;                           // pixels of the outline, and beside the text (docs_style.js)
const NARROW = { index: 760, outline: 1050 };          // up to this width of the tab a list opens over the page instead of beside it

/** @typedef {{width: number, size: number, face: string, theme: string, index: boolean, outline: boolean}} Choice */

/** @param {string | null | undefined} text @returns {any} */
function parse(text) { try { return JSON.parse(text || 'null'); } catch { return null; } }

/** What was kept, with anything odd replaced by the default. @param {string | null} text @param {{reading?: string | null, wide?: string | null}} [old] @returns {Choice} */
export function readChoice(text, old = {}) {
  let kept = parse(text);
  if (!kept && (old.reading || old.wide)) {
    const was = parse(old.reading);
    kept = { width: was?.width >= 2400 ? 0 : was?.width, size: was?.size, index: old.wide !== '1', outline: old.wide !== '1' };
  }
  const number = (/** @type {any} */ v, /** @type {{min: number, max: number, normal: number}} */ r) => (typeof v === 'number' && v >= r.min && v <= r.max ? v : r.normal);
  const name = (/** @type {any} */ v, /** @type {Record<string, string>} */ all, /** @type {string} */ normal) => (typeof v === 'string' && Object.hasOwn(all, v) ? v : normal);
  return { width: kept?.width === 0 ? 0 : number(kept?.width, WIDTH), size: number(kept?.size, SIZE), face: name(kept?.face, FACES, 'sans'), theme: name(kept?.theme, THEMES, 'auto'),
    index: kept?.index !== false, outline: kept?.outline !== false };
}

/** A button that opens a small panel below itself. @param {string} label @param {string} name @param {...any} content */
export function menu(label, name, ...content) {
  const panel = h('div', { class: 'docs-menu', popover: 'auto', role: 'group', 'aria-label': name }, content);
  const button = h('button', { type: 'button', class: 'btn btn-sm', title: name, 'aria-label': name, 'aria-haspopup': 'true', onclick: () => {
    const r = button.getBoundingClientRect();
    panel.style.inset = `${r.bottom + 8}px ${Math.max(8, innerWidth - r.right)}px auto auto`;
    /** @type {any} */ (panel).togglePopover();
  } }, label);
  return { button, panel, close: () => { if (panel.matches(':popover-open')) /** @type {any} */ (panel).hidePopover(); } };
}

/** Characters of running text that fit on a line. @param {HTMLElement} page */
function charsPerLine(page) {
  const pen = document.createElement('canvas').getContext('2d'), css = getComputedStyle(page);
  if (!pen || !page.clientWidth) return 0;
  pen.font = `${css.fontSize} ${css.fontFamily}`;
  const sample = 'the lidar points of a moving car are shifted against its label ';
  return Math.round((page.clientWidth - parseFloat(css.paddingLeft) - parseFloat(css.paddingRight)) / (pen.measureText(sample).width / sample.length));
}

/**
 * @param {HTMLElement} frame the tab @param {{around: (change: () => void) => void, recolour: () => void}} on
 * `around` runs a change and keeps the place in the text; `recolour` after another theme
 */
export function readingControls(frame, on) {
  /** @type {Choice} */ let choice;
  try { choice = readChoice(localStorage.getItem(KEY), { reading: localStorage.getItem(OLD.reading), wide: localStorage.getItem(OLD.wide) }); } catch { choice = readChoice(null); }
  /** @type {'' | 'index' | 'outline'} */ let over = '';               // the list that is open over the page of a narrow tab
  let hasOutline = false;

  const range = (/** @type {string} */ label, /** @type {'width' | 'size'} */ name, /** @type {{min: number, max: number, step: number}} */ r) =>
    /** @type {HTMLInputElement} */ (h('input', { type: 'range', min: r.min, max: r.max, step: r.step, 'aria-label': label, oninput: (/** @type {Event} */ e) => set({ [name]: Number(/** @type {HTMLInputElement} */ (e.target).value) }) }));
  const width = range('Page width', 'width', WIDTH), size = range('Text size', 'size', SIZE);
  const widthOut = h('output'), sizeOut = h('output'), chars = h('p', { class: 'docs-menu-note' });
  const full = h('button', { type: 'button', class: 'btn btn-sm', title: 'Use the whole width of the window', onclick: () => set({ width: choice.width ? 0 : WIDTH.normal }) }, 'Full');
  const pick = (/** @type {'face' | 'theme'} */ name, /** @type {Record<string, string>} */ all) => Object.entries(all).map(([key, label]) =>
    h('button', { type: 'button', class: 'docs-choice', 'data-key': key, onclick: () => set({ [name]: key }) }, h('span', { class: `docs-swatch ${name}`, 'data-reading': name === 'theme' ? key : null, 'aria-hidden': 'true' }, 'Aa'), label));
  const faces = pick('face', FACES), themes = pick('theme', THEMES);
  const type = menu('Aa', 'Text size and typeface', h('label', null, h('span', null, 'Text size'), sizeOut, size), h('div', { class: 'docs-choices' }, faces), chars,
    h('button', { type: 'button', class: 'btn btn-sm', onclick: () => set({ width: WIDTH.normal, size: SIZE.normal, face: 'sans' }) }, 'Reset width and text'));
  type.button.addEventListener('click', () => { const page = /** @type {HTMLElement | null} */ (frame.querySelector('.docs-scroll > .docs-page')); const n = page ? charsPerLine(page) : 0; chars.textContent = n ? `About ${n} characters per line. 70 to 110 read best.` : ''; });
  const theme = menu('Theme', 'Theme for reading', themes, h('p', { class: 'docs-menu-note' }, 'Only for this tab. The key t changes the workbench, and this tab with it when "Same as the workbench" is chosen.'));
  const list = (/** @type {'index' | 'outline'} */ name, /** @type {string} */ label, /** @type {string} */ key) => h('button', { type: 'button', class: 'btn btn-sm docs-switch', 'aria-keyshortcuts': key, onclick: () => toggle(name) }, label);
  const index = list('index', 'Index', '['), outline = list('outline', 'Outline', ']');
  frame.append(type.panel, theme.panel);

  const narrow = (/** @type {'index' | 'outline'} */ name) => frame.clientWidth > 0 && frame.clientWidth <= NARROW[name];
  const visible = (/** @type {'index' | 'outline'} */ name) => (narrow(name) ? over === name : choice[name]) && (name === 'index' || hasOutline);
  function drawLists() {
    for (const [name, button] of /** @type {['index' | 'outline', HTMLElement][]} */ ([['index', index], ['outline', outline]])) {
      const shown = visible(name);
      frame.classList.toggle(`no-${name}`, !shown);
      frame.classList.toggle(`over-${name}`, shown && narrow(name));
      button.setAttribute('aria-pressed', String(shown));
    }
    index.title = `${visible('index') ? 'Hide' : 'Show'} the list of documents ( [ )`;
    outline.title = hasOutline ? `${visible('outline') ? 'Hide' : 'Show'} the sections of this page ( ] )` : 'This page has no sections';
    outline.toggleAttribute('disabled', !hasOutline);
  }
  function apply() {
    frame.style.setProperty('--docs-width', choice.width ? `${choice.width}px` : 'none');
    frame.style.setProperty('--docs-size', `${choice.size}px`);
    frame.dataset.face = choice.face;
    if (choice.theme === 'auto') delete frame.dataset.reading; else frame.dataset.reading = choice.theme;
    size.value = String(choice.size);
    sizeOut.textContent = `${choice.size} px`;
    full.setAttribute('aria-pressed', String(!choice.width));
    for (const [all, now] of /** @type {[HTMLElement[], string][]} */ ([[faces, choice.face], [themes, choice.theme]])) for (const b of all) b.setAttribute('aria-pressed', String(b.dataset.key === now));
    drawLists();
    fitRange();
  }
  /** The slider ends where the window ends, so every part of it does something. */
  function fitRange() {
    const room = (frame.querySelector('.docs-scroll')?.clientWidth || 0) - (visible('outline') && !narrow('outline') ? LIST : 0) - EDGES;
    const most = room > 0 ? Math.min(WIDTH.max, Math.max(WIDTH.min + WIDTH.step, Math.ceil(room / WIDTH.step) * WIDTH.step)) : WIDTH.max;
    const small = room > 0 && room <= WIDTH.min + 2 * WIDTH.step;                 // the page fills the window at any setting
    width.disabled = small;
    width.title = small ? 'The window leaves no more room. Hide the index or the outline.' : '';
    width.max = String(most);
    width.value = String(choice.width ? Math.min(choice.width, most) : most);
    widthOut.textContent = !choice.width ? 'Full' : `${small ? Math.round(room) : width.value} px`;
  }
  /** @param {Partial<Choice>} change */
  function set(change) {
    const before = choice.theme;
    choice = { ...choice, ...change };
    try { localStorage.setItem(KEY, JSON.stringify(choice)); } catch { /* not remembered */ }
    on.around(apply);
    if (choice.theme !== before) on.recolour();
  }
  /** @param {'index' | 'outline'} name @param {boolean} [to] */
  function toggle(name, to = !visible(name)) {
    if (narrow(name)) { over = to ? name : ''; on.around(() => { drawLists(); fitRange(); }); } else set({ [name]: to });
  }
  const sized = new ResizeObserver(() => { drawLists(); fitRange(); });
  sized.observe(frame);
  apply();
  return {
    index, outline, toggle,
    controls: [h('label', { class: 'docs-width', title: 'Page width' }, h('span', null, 'Width'), width, widthOut), full, type.button, theme.button],
    /** A page is on screen. @param {boolean} sections it has an outline */
    page: (sections) => { hasOutline = sections; over = ''; drawLists(); fitRange(); },
    /** A place was chosen: a list that lies over the page goes away. */
    settle: () => { if (over) { over = ''; drawLists(); } },
    close: () => { sized.disconnect(); type.panel.remove(); theme.panel.remove(); },
  };
}
