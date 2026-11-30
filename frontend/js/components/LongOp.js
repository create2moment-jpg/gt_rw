// @ts-check
/**
 * Progress + Cancel for long operations (self-test, studies, exports): a slim inline bar with "n / m" or an
 * indeterminate stripe, the elapsed time and a Cancel button that aborts the operation's AbortController (requests
 * passed the signal are cancelled; the server stops at its next cancellation point).
 *   const op = longOp(host, 'Self-test', async (signal, progress) => { ...; progress(done, total, text); });
 *   await op.done;   // resolves with the function's value, or rejects (AbortError when cancelled)
 */
import { h } from '../core/util.js';

/**
 * @template T
 * @param {HTMLElement} host @param {string} label
 * @param {(signal: AbortSignal, progress: (done: number, total: number | null, text?: string) => void) => Promise<T>} fn
 */
export function longOp(host, label, fn) {
  const ctl = new AbortController();
  const fill = h('div', { class: 'pbar-fill' });
  const text = h('span', { class: 'mono' });
  const cancel = h('button', { class: 'btn btn-sm', onclick: () => { ctl.abort(); cancel.setAttribute('disabled', ''); text.textContent = 'cancelling…'; } }, 'Cancel');
  const el = h('div', { class: 'longop', role: 'status' }, h('strong', null, label), h('div', { class: 'longop-bar indeterminate' }, fill), text, cancel);
  host.append(el);
  const t0 = performance.now();
  const tick = setInterval(() => { if (!ctl.signal.aborted) el.dataset.elapsed = `${((performance.now() - t0) / 1000).toFixed(0)} s`; }, 1000);
  /** @param {number} done @param {number | null} total @param {string} [msg] */
  const progress = (done, total, msg) => {
    const bar = /** @type {HTMLElement} */ (el.querySelector('.longop-bar'));
    bar.classList.toggle('indeterminate', !total);
    if (total) fill.style.transform = `scaleX(${Math.max(0.02, Math.min(1, done / total))})`;
    text.textContent = `${total ? `${done} / ${total}` : ''}${msg ? ` ${msg}` : ''} · ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  };
  const done = (async () => {
    try {
      return await fn(ctl.signal, progress);
    } finally {
      clearInterval(tick);
      el.remove();
    }
  })();
  return { done, abort: () => ctl.abort(), signal: ctl.signal, el };
}
