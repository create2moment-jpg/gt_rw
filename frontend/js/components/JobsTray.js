// @ts-check
/**
 * Page-wide tray of background jobs (W32: run summary, tracks, FP signatures / clusters, studies computed by the
 * backend's job layer, api/jobs.js). Every job a request is waiting for gets one LongOp row (bar "done / total chunks",
 * sequences, eta, elapsed time, Cancel). Cancel stops the job on the server (finished chunks stay persisted, the same
 * request later resumes). A row goes away when the job is final or no request waits for it any more.
 */
import { h } from '../core/util.js';
import { longOp } from './LongOp.js';
import { JOB_FINAL, jobLabel, jobProgressText, onJobUpdate } from '../api/jobs.js';

/** @param {HTMLElement} parent @returns {{dispose: () => void, host: HTMLElement}} */
export function mountJobsTray(parent) {
  const host = h('div', { class: 'jobs-tray', 'aria-label': 'Background jobs' });
  parent.append(host);
  /** @type {Map<string, {finish: () => void, progress: (job: any) => void}>} */
  const rows = new Map();
  const off = onJobUpdate((job, info) => {
    let row = rows.get(job.id);
    if (JOB_FINAL.includes(job.state) || info.detached) {
      if (row) { row.finish(); rows.delete(job.id); }
      return;
    }
    if (!row) {
      /** @type {() => void} */ let finish = () => {};
      const finished = new Promise((/** @type {(v?: any) => void} */ resolve) => { finish = resolve; });
      /** @type {((done: number, total: number | null, text?: string) => void) | null} */ let bar = null;
      const op = longOp(host, jobLabel(job), async (signal, progress) => {
        bar = progress;
        signal.addEventListener('abort', () => { info.cancel?.().catch(() => {}); finish(); }, { once: true });
        await finished;
      });
      op.done.catch(() => {});
      const r = { finish, progress: (/** @type {any} */ j) => { if (bar) bar(j.progress?.done || 0, j.progress?.total || null, jobProgressText(j)); } };
      rows.set(job.id, r);
      row = r;
    }
    row.progress(job);
  });
  return { host, dispose: () => { off(); for (const r of rows.values()) r.finish(); rows.clear(); host.remove(); } };
}
