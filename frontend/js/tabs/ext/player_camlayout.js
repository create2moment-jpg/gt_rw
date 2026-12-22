// @ts-check
/** Usual arrangement of the cameras of the Sensor Player: focus, surround grid, custom widths, primary camera large (used by player.js). */
import { applyGrid } from '../../components/cameraLayout.js';

/**
 * @param {{ts: any, cams: any[], frameCams: any[], camHost: HTMLElement, camRest: HTMLElement, primaryCamId: () => string | null}} o
 *   ts: tab state (camSize, camFocus, camHero, camWidths); cams: the camera views in the order of frameCams; camRest: grid for cameras that do not fit
 */
export function layoutCams({ ts, cams, frameCams, camHost, camRest, primaryCamId }) {
  camHost.dataset.size = ts.camSize;
  camHost.classList.toggle('focused', !!ts.camFocus);
  const { surround, place } = applyGrid(camHost, ts.camFocus ? [] : frameCams);   // a focused camera is shown alone in every layout
  if (surround) {
    camHost.classList.remove('free-layout', 'hero-layout');
    cams.forEach((cv, k) => {
      if (cv.root.parentNode !== camHost) camHost.append(cv.root);
      cv.root.classList.remove('cam-hero');
      cv.root.hidden = false;
      if (frameCams[k]) place(cv.root, frameCams[k].id);
    });
    camRest.hidden = true;
    return;
  }
  // custom sizes (a camera's corner grip was dragged): wrapping row, each camera at its own width
  const free = !!ts.camWidths && !ts.camFocus;
  camHost.classList.toggle('free-layout', free);
  if (free) {
    const prim = primaryCamId();
    camHost.classList.remove('hero-layout');
    camHost.style.gridTemplateColumns = '';
    cams.forEach((cv, k) => {
      const id = frameCams[k] && frameCams[k].id;
      if (cv.root.parentNode !== camHost) camHost.append(cv.root);
      cv.root.classList.remove('cam-hero');
      cv.root.style.gridColumn = '';
      cv.root.style.gridRow = '';
      const w = (ts.camWidths || {})[id];
      cv.root.style.width = `${w || 320}px`;
      cv.root.style.order = id === prim ? '-1' : '';   // the primary camera stays first
      cv.root.hidden = false;
    });
    camRest.hidden = true;
    return;
  }
  cams.forEach((cv) => { cv.root.style.width = ''; cv.root.style.order = ''; });
  const hero = ts.camHero && !ts.camFocus ? primaryCamId() : null;
  const heroK = hero ? frameCams.findIndex((/** @type {any} */ c) => c.id === hero) : -1;
  // primary camera left, up to four others as a 2 x 2 block right, column widths from the image aspects so the
  // primary's height equals the block's: it then gets about twice the area of the four together. Only when the
  // dock is wide enough; further cameras go to a normal grid below.
  const big = heroK >= 0 && frameCams.length > 1 && camHost.clientWidth >= 700;
  cams.forEach((cv, k) => {
    const id = frameCams[k] && frameCams[k].id;
    cv.root.hidden = !!ts.camFocus && id !== ts.camFocus;
    cv.root.classList.toggle('cam-hero', big && k === heroK);
    cv.root.style.gridColumn = '';
    cv.root.style.gridRow = '';
  });
  camHost.classList.toggle('hero-layout', big);
  camHost.style.gridTemplateColumns = '';
  const others = cams.map((_, k) => k).filter((k) => k !== heroK);
  if (!big) {
    for (const k of others) if (cams[k].root.parentNode !== camHost) camHost.append(cams[k].root);
    camRest.hidden = true;
    return;
  }
  const side = others.slice(0, 4);
  const rest = others.slice(4);
  const aspect = (/** @type {number} */ k) => {
    const sz = frameCams[k] && frameCams[k].image_size;
    return sz && sz[0] > 0 && sz[1] > 0 ? sz[0] / sz[1] : 1.6;
  };
  const sideCols = side.length >= 2 ? 2 : 1;
  const sideRows = Math.ceil(side.length / sideCols);
  const arSide = side.reduce((a, k) => a + aspect(k), 0) / Math.max(1, side.length);
  const ratio = Math.max(1, (sideRows * aspect(heroK)) / (arSide * sideCols) * sideCols);   // hero width / side column width
  camHost.style.gridTemplateColumns = `${ratio.toFixed(3)}fr ${'1fr '.repeat(sideCols).trim()}`;
  const heroRoot = cams[heroK].root;
  heroRoot.style.gridColumn = '1';
  heroRoot.style.gridRow = `1 / span ${sideRows}`;
  side.forEach((k, i) => {
    const r = cams[k].root;
    if (r.parentNode !== camHost) camHost.append(r);
    r.style.gridColumn = String(2 + (i % sideCols));
    r.style.gridRow = String(1 + Math.floor(i / sideCols));
  });
  for (const k of rest) if (cams[k].root.parentNode !== camRest) camRest.append(cams[k].root);
  camRest.hidden = rest.length === 0;
  camRest.dataset.size = ts.camSize;
}
