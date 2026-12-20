// @ts-check
/**
 * Optional add-on tabs (TabDef.probe, tabs/registry.js): the nav entry is hidden until the backend says the add-on is available. The probe runs
 * once at start (a changed setting needs a reload of the page). An unreachable backend, an error answer, a 404 (extension not loaded), an
 * answer without ``available: true`` (or the flag named by ``probeKey``, e.g. ``enabled`` for the Model Forensic tab, which shows its Setup card when the add-on is on but not found) and the mock mode all leave the entry hidden; nothing is shown to the user.
 */

/**
 * @param {{querySelector: (sel: string) => any}} nav the sidebar element
 * @param {Array<{id: string, probe?: string, probeKey?: string}>} tabs
 * @param {{mode: string, _send: (method: string, url: string, a: any, b: any, kind: string) => Promise<any>}} client
 * @returns {Promise<string[]>} the ids of the tabs that are shown
 */
export async function probeTabs(nav, tabs, client) {
  /** @type {string[]} */ const shown = [];
  for (const t of tabs) {
    if (!t.probe) continue;
    const btn = nav.querySelector(`.nav-btn[data-tab="${t.id.replace(/["\\]/g, '')}"]`);
    if (!btn) continue;
    btn.style.display = 'none';
    if (client.mode !== 'api') continue;
    try {
      const st = await client._send('GET', t.probe, undefined, undefined, 'json');
      if (st && st[t.probeKey || 'available'] === true) { btn.style.display = ''; shown.push(t.id); }
    } catch { /* stays hidden */ }
  }
  return shown;
}
