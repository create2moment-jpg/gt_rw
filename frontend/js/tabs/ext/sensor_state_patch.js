// @ts-check
/**
 * Redraw a region without replacing its elements: the bar and the table header of the sensor state layer are drawn again on every frame step,
 * and a new element would close an open menu and drop the focus. `patchRegion` builds the new content, and when its structure (`sig`) is the
 * one on screen, copies only what differs (texts, classes, titles, checked / disabled / hidden, values of fields that have no focus) onto the
 * elements that are there. Else the region is replaced.
 */

/** Same tags in the same places. @param {Node} a @param {Node} b @param {boolean} [root] the two roots are containers: only their children count @returns {boolean} */
function sameShape(a, b, root = false) {
  if ((!root && a.nodeName !== b.nodeName) || a.childNodes.length !== b.childNodes.length) return false;
  for (let i = 0; i < a.childNodes.length; i++) if (!sameShape(a.childNodes[i], b.childNodes[i])) return false;
  return true;
}

/** @param {Element} a on screen @param {Element} b new */
function copyAttributes(a, b) {
  for (const n of a.getAttributeNames()) if (!b.hasAttribute(n)) a.removeAttribute(n);
  for (const n of b.getAttributeNames()) { const v = /** @type {string} */ (b.getAttribute(n)); if (a.getAttribute(n) !== v) a.setAttribute(n, v); }
}

/** @param {Node} a on screen @param {Node} b new */
function copy(a, b) {
  if (a.nodeType === Node.TEXT_NODE) { if (/** @type {Text} */ (a).data !== /** @type {Text} */ (b).data) /** @type {Text} */ (a).data = /** @type {Text} */ (b).data; return; }
  if (a.nodeType !== Node.ELEMENT_NODE) return;
  const x = /** @type {HTMLElement} */ (a), y = /** @type {HTMLElement} */ (b);
  copyAttributes(x, y);
  if (x instanceof HTMLInputElement && y instanceof HTMLInputElement) {
    if (x.type === 'checkbox') x.checked = y.checked;
    else if (document.activeElement !== x) x.value = y.value;
    return;
  }
  if (x instanceof HTMLSelectElement) { if (document.activeElement !== x && x.value !== /** @type {HTMLSelectElement} */ (y).value) x.value = /** @type {HTMLSelectElement} */ (y).value; return; }   // the options are the same: sig
  if (x instanceof HTMLButtonElement && y instanceof HTMLButtonElement) x.disabled = y.disabled;
  for (let i = 0; i < x.childNodes.length; i++) copy(x.childNodes[i], y.childNodes[i]);
}

/**
 * @param {HTMLElement} host the region (its children are replaced or patched)
 * @param {Node[]} fresh the new content
 * @param {string} sig structure of the new content: what decides which handlers and options the elements need
 * @returns {boolean} true when the elements stayed
 */
export function patchRegion(host, fresh, sig) {
  const tmp = document.createElement('div');
  tmp.append(...fresh);
  if (host.dataset.sig === sig && sameShape(host, tmp, true)) {
    for (let i = 0; i < host.childNodes.length; i++) copy(host.childNodes[i], tmp.childNodes[i]);
    return true;
  }
  host.dataset.sig = sig;
  host.replaceChildren(...Array.from(tmp.childNodes));
  return false;
}
