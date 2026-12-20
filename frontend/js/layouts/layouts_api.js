// @ts-check
/** Layouts add-on, backend calls (/api/x/layouts). Thin: validation lives in the backend, rules in layouts_logic.js. */

const BASE = '/api/x/layouts';

/** @param {any} client @returns {Promise<{enabled: boolean, collisions: Array<{id: string, title: string}>, layouts: any[], problems: string[], local_dir: string, repo_dir: string}>} */
export async function loadState(client) {
  const r = await client._send('GET', `${BASE}/`, undefined, undefined, 'json');
  return { enabled: !!(r && r.enabled), collisions: (r && r.collisions) || [], layouts: (r && r.layouts) || [], problems: (r && r.problems) || [], local_dir: (r && r.local_dir) || '', repo_dir: (r && r.repo_dir) || '' };
}

/** @param {any} client @param {any} doc a document from layouts_logic.toSave @returns {Promise<{layout: any, warnings: string[]}>} */
export function saveLocal(client, doc) {
  return client._send('PUT', `${BASE}/local`, undefined, doc, 'json');
}

/** @param {any} client @param {string} id */
export function deleteLocal(client, id) {
  return client._send('DELETE', `${BASE}/local?id=${encodeURIComponent(id)}`, undefined, undefined, 'json');
}

/** @param {any} client @param {string} id @returns {Promise<{layout: any}>} */
export function renameCollision(client, id) {
  return client._send('POST', `${BASE}/rename`, undefined, { id }, 'json');
}

/** @param {any} client @param {string} text TOML @returns {Promise<{layout: any, warnings: string[]}>} */
export function importText(client, text) {
  return client._send('POST', `${BASE}/import`, undefined, { text }, 'json');
}

/** @param {any} client @param {string} id @returns {Promise<string>} the TOML text */
export async function exportText(client, id) {
  const buf = await client._send('GET', `${BASE}/export?id=${encodeURIComponent(id)}`, undefined, undefined, 'binary');
  return new TextDecoder().decode(buf);
}
