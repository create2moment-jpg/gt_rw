// @ts-check
/**
 * The button "Report": asks for the page about the chosen run, then gives two links, Open and Save, and the same page as Markdown for an AI agent
 * (a file, or on the clipboard). Real links, so no popup blocker stands in the way
 * after the wait. The page is a file of its own (no script, no outside resource); it lives in this browser tab until the next one or a change of tab.
 */
import { h, clear, copyText, isAbortError } from '../../core/util.js';
import { toast } from '../../components/ui.js';
import { refusal } from './metrics_logic.js';
import { reportKey, reportRequest, reportRun, reportTitle } from './metrics_report_logic.js';

/**
 * @param {{api: any, st: any, sets: () => any[], me: string, prepare?: () => Promise<void>}} o `prepare`: before the page is asked for, where the run
 * must be found first (it fills `st` and what `sets` gives; what it throws is shown as the reason)
 * @returns {{el: HTMLElement, draw: () => void, unmount: () => void}} `draw`: after the choice of the runs changed
 */
export function createReportButton({ api, st, sets, me, prepare }) {
  const el = h('div', { class: 'mx-row', style: 'margin-left:auto', 'aria-live': 'polite' });
  /** @type {AbortController | null} */ let ctl = null;
  /** @type {{url: string, name: string, run: string, key: string, text: string, textUrl: string} | null} */ let page = null;
  let error = '';
  const dim = (/** @type {string} */ t) => h('span', { class: 'mx-purpose', style: 'margin:0' }, t);

  function forget() {
    if (page) [page.url, page.textUrl].filter(Boolean).forEach((u) => URL.revokeObjectURL(u));
    page = null;
  }

  async function make() {
    const mine = (ctl = new AbortController());
    forget();
    error = '';
    draw();
    try {
      if (prepare) await prepare();
      if (ctl !== mine) return;
      const key = reportKey(st), run = reportRun(st, sets());
      const got = await api.post('metrics/report', reportRequest(st, me), mine.signal);
      if (ctl !== mine) return;
      const file = (/** @type {string} */ text, /** @type {string} */ type) => URL.createObjectURL(new Blob([text], { type: `${type};charset=utf-8` }));
      const text = got.markdown || '';
      page = { url: file(got.html, 'text/html'), name: got.name, run, key, text, textUrl: text ? file(text, 'text/markdown') : '' };
    } catch (err) {
      if (ctl !== mine) return;
      if (!isAbortError(err) && /** @type {any} */ (err).code !== 'cancelled') error = refusal(/** @type {any} */ (err), '').message;
    }
    ctl = null;
    draw();
  }

  function stop() {
    if (!ctl) return;
    ctl.abort();
    ctl = null;
    api.post('metrics/cancel', { client: me }).catch(() => {});
  }

  function draw() {
    if (page && page.key !== reportKey(st)) forget();
    clear(el);
    if (ctl) { el.append(dim('Making the report …'), h('button', { class: 'btn', type: 'button', onclick: () => { stop(); draw(); } }, 'Stop')); return; }
    if (error) el.append(h('span', { class: 'mx-purpose', style: 'margin:0;max-width:60ch', role: 'alert' }, error));
    if (page) {
      el.append(dim(`Report of ${page.run} is ready.`), h('a', { class: 'btn btn-primary', style: 'text-decoration:none', href: page.url, target: '_blank', rel: 'noopener' }, 'Open'),
        h('a', { class: 'btn', style: 'text-decoration:none', href: page.url, download: page.name }, 'Save'));
      const { text, textUrl, name } = page;
      if (text) {
        el.append(h('a', { class: 'btn', style: 'text-decoration:none', href: textUrl, download: name.replace(/\.html$/, '.md'), title: 'The same report as Markdown, with rules for the reader: give the file to your local AI agent' }, 'Save for AI agent'),
          h('button', { class: 'btn', type: 'button', title: 'The same text on the clipboard: paste it into the chat of an AI agent',
            onclick: async () => { const ok = await copyText(text); toast(ok ? 'Report copied: paste it into the chat of your AI agent' : 'Copy is not possible here: use "Save for AI agent"', ok ? 'info' : 'warn'); } }, 'Copy for AI agent'));
      }
      return;
    }
    el.append(h('button', { class: 'btn', type: 'button', title: reportTitle(st, sets()), onclick: make }, error ? 'Try again' : 'Report'));
  }

  draw();
  return { el, draw, unmount() { stop(); forget(); } };
}
