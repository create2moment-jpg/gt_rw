// @ts-check
/**
 * Pictures of the documents (svg, png) as numbered figures with a caption and the large view. A picture is shown as an <img> from memory:
 * there an SVG cannot run scripts or load anything. Our own figures (tools/docs_figures) follow the theme of the workbench.
 */
import { h, clear } from '../../core/util.js';
import { openLarge } from '../../components/diagram.js';

const TYPES = /** @type {Record<string, string>} */ ({ svg: 'image/svg+xml', png: 'image/png' });
const PNG_SCALE = 2;

/** @param {{type: string, data: string}} got @param {string} theme light | dark @returns {Blob} */
export function pictureBlob(got, theme) {
  const type = TYPES[got.type];
  if (!type) throw new Error(`Only svg and png pictures are shown, not ${got.type}`);
  /** @type {Uint8Array<ArrayBuffer> | string} */ let bytes = Uint8Array.from(atob(got.data), (c) => c.charCodeAt(0));
  if (got.type === 'svg') bytes = new TextDecoder().decode(bytes).replace(/<svg\b(?![^>]*\sdata-theme=)/, `<svg data-theme="${theme}"`);
  return new Blob([bytes], { type });
}

const themeNow = () => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');

/** @param {HTMLImageElement} img @param {string} name */
function savePng(img, name) {
  const canvas = /** @type {HTMLCanvasElement} */ (h('canvas', { width: img.naturalWidth * PNG_SCALE, height: img.naturalHeight * PNG_SCALE }));
  canvas.getContext('2d')?.drawImage(img, 0, 0, canvas.width, canvas.height);
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    h('a', { href: url, download: `${name}.png` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  });
}

/**
 * @param {string} path of the picture in the workspace @param {string} alt @param {Node[]} caption @param {number} number
 * @param {(path: string) => Promise<{type: string, data: string}>} load
 * @returns {{el: HTMLElement, draw: () => Promise<void>, free: () => void}} `draw` again after a change of the theme
 */
export function figureCard(path, alt, caption, number, load) {
  const name = (path.split('/').pop() || 'figure').replace(/\.\w+$/, '');
  const img = /** @type {HTMLImageElement} */ (h('img', { alt }));
  const open = h('button', { type: 'button', class: 'docs-figure-open', 'aria-label': `Enlarge figure ${number}: ${alt}`, title: 'Enlarge', disabled: true, onclick: () => {
    openLarge(img, { label: `Figure ${number}`, tools: [h('button', { type: 'button', class: 'btn btn-sm', onclick: () => savePng(img, name) }, 'Save as PNG')] });
  } }, img);
  const el = h('figure', { class: 'docs-figure' }, open, h('figcaption', null, h('b', null, `Figure ${number}`), ' ', caption.length ? caption : alt));
  /** @type {Promise<{type: string, data: string}> | null} */ let got = null;
  let url = '', freed = false, turn = 0;
  return {
    el,
    draw: async () => {
      const mine = ++turn;
      try {
        got ??= load(path);
        const next = URL.createObjectURL(pictureBlob(await got, themeNow()));
        if (freed || mine !== turn) { URL.revokeObjectURL(next); return; }
        const old = url;
        url = next;
        img.src = next;
        await img.decode();
        if (old) URL.revokeObjectURL(old);
        img.style.maxWidth = `${Math.round(img.naturalWidth * 1.25)}px`;
        open.removeAttribute('disabled');
      } catch (e) {
        if (freed || mine !== turn) return;              // left the page, or a newer drawing is on its way
        clear(open).append(h('span', { class: 'docs-figure-missing' }, `The picture ${path} cannot be shown: ${String(/** @type {any} */ (e)?.message || e)}`));
      }
    },
    free: () => { freed = true; if (url) URL.revokeObjectURL(url); },
  };
}
