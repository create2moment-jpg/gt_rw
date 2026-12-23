// @ts-check
/** What of the remembered position cannot exist. No DOM. Tests: tests/frontend/test_registry.js. */

/**
 * The run list was read and is empty: a remembered run (from the address or an earlier visit) is gone, so the pages show their empty state
 * instead of asking for it. A list that could not be read says nothing: nothing is cleared then.
 * @param {{run: string | null, runB: string | null, seq: string | null}} state @param {boolean} listed the list was read
 * @returns {{run: null, runB: null, seq: null} | null}
 */
export function emptyRunsPatch(state, listed) {
  return listed && (state.run || state.runB || state.seq) ? { run: null, runB: null, seq: null } : null;
}
