// @ts-check
/**
 * "Reload data" (top-bar button, Shift+R): drop what the browser remembers about runs and ask the backend again. Pure helpers around the
 * client and the data service so the steps can be tested without the page. The backend itself needs no refresh call: GET /api/runs lists the
 * runs folder on every request and a run whose manifest changed on disk is re-opened by the store (store.py `Store.get`).
 */
import { frameList } from './frameIndex.js';

/**
 * Forget the cached manifests, frames, tensors and profiles, then fetch the run list again.
 * @param {{client: {invalidate: (prefix?: string) => void, runs: (o?: any) => Promise<any>}, data: {clearCaches: () => void}, frameBuffer?: {clear: () => void} | null}} deps
 * @returns {Promise<any[]>} the fresh run list
 */
export async function reloadData({ client, data, frameBuffer }) {
  data.clearCaches();
  client.invalidate();
  if (frameBuffer) frameBuffer.clear();
  const runs = await client.runs({ cache: false });
  return Array.isArray(runs) ? runs : [];
}

/**
 * Choosing a run in the selector: its manifest is loaded first (so the frame is corrected in the same update), and only the latest choice is
 * applied when the manifests arrive out of order.
 * @param {{data: {manifest: (run: string) => Promise<any>}, store: {set: (patch: any) => void}}} deps
 * @returns {(run: string | null) => Promise<boolean>} true when this choice was applied
 */
export function createRunPicker({ data, store }) {
  let latest = 0;
  return async (run) => {
    const mine = ++latest;
    if (run) {
      try { await data.manifest(run); } catch { /* ensureValid reports it */ }
    }
    if (mine !== latest) return false;
    store.set({ run });
    return true;
  };
}

/**
 * The sequence and frame "Go to first frame" shows: the first frame of `seq`, else of the first sequence. null when the run has no frames.
 * @param {any} manifest @param {string | null} seq
 * @returns {{seq: string, frame: number} | null}
 */
export function firstFrameOf(manifest, seq) {
  const ids = manifest && Array.isArray(manifest.sequences) ? manifest.sequences.map((/** @type {any} */ x) => x.id) : [];
  const s = seq && ids.includes(seq) ? seq : ids[0];
  if (!s) return null;
  const fl = frameList(manifest, s);
  return fl.length ? { seq: s, frame: fl[0] } : null;
}
