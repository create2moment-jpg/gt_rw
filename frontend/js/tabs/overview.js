// @ts-check
/** Capture overview: the summary of the capture chosen in the top bar (overview_capture.js). The results of evaluated models are the Scorecard (scorecard.js). */
import { h } from '../core/util.js';
import { mountCapture } from './overview_capture.js';

/** @param {HTMLElement} root @param {import('./registry.js').AppContext} ctx */
export function mount(root, ctx) {
  const host = h('div', { class: 'ov-host' });
  const lead = h('div', { class: 'ov-lead-on' }, 'Looking for the results of an evaluated model?', ' ',
    h('button', { class: 'lc-more', type: 'button', onclick: () => ctx.navigate('scorecard') }, 'Open the Scorecard'));
  root.append(h('div', { class: 'tab overview' }, lead, host));
  const view = mountCapture(host, ctx);
  return { unmount: () => view.unmount() };
}
