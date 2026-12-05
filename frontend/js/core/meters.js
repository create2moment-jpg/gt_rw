// @ts-check
/**
 * Top-bar load meters (owner request 2026-12-05): CPU %, GPU % (the busiest GPU), GPU memory % of the whole machine,
 * from GET /api/hardware/live (backend hardware/live.py). Pure helpers; main.js draws and polls them.
 */

/** ok < 70 % <= busy < 90 % <= high. @param {number | null | undefined} pct */
export function level(pct) {
  if (pct === null || pct === undefined || !Number.isFinite(pct)) return 'none';
  return pct >= 90 ? 'high' : pct >= 70 ? 'busy' : 'ok';
}

/** The meters to show: [{key, label, pct, level}]; GPU meters only when the machine has an NVIDIA GPU. @param {any} u */
export function meters(u) {
  const s = (u && u.summary) || {};
  /** @type {Array<{key: string, label: string, pct: number, level: string}>} */ const out = [];
  if (s.cpu_pct !== null && s.cpu_pct !== undefined) out.push({ key: 'cpu', label: 'CPU', pct: Math.round(s.cpu_pct), level: level(s.cpu_pct) });
  if (s.gpu_pct !== null && s.gpu_pct !== undefined) out.push({ key: 'gpu', label: 'GPU', pct: Math.round(s.gpu_pct), level: level(s.gpu_pct) });
  if (s.vram_pct !== null && s.vram_pct !== undefined) out.push({ key: 'vram', label: 'VRAM', pct: Math.round(s.vram_pct), level: level(s.vram_pct) });
  return out;
}

/** Hover text: every GPU, CPU cores and load, RAM. @param {any} u */
export function details(u) {
  if (!u) return '';
  const lines = [];
  for (const g of u.gpus || []) {
    const extra = [g.temp_c !== null && g.temp_c !== undefined ? `${Math.round(g.temp_c)} °C` : null,
      g.power_w !== null && g.power_w !== undefined ? `${Math.round(g.power_w)}${g.power_limit_w ? ` / ${Math.round(g.power_limit_w)}` : ''} W` : null].filter(Boolean).join(', ');
    lines.push(`GPU ${g.index} ${g.name}: ${g.util_pct ?? '?'} % busy, memory ${(g.mem_used_mb / 1024).toFixed(1)} / ${(g.mem_total_mb / 1024).toFixed(1)} GB (${Math.round(g.mem_pct)} %)${extra ? `, ${extra}` : ''}`);
  }
  if (!(u.gpus || []).length && u.gpu_error) lines.push(`GPU: ${u.gpu_error}`);
  const c = u.cpu || {};
  if (c.pct !== null && c.pct !== undefined) lines.push(`CPU: ${Math.round(c.pct)} % of ${c.cores || '?'} cores${c.load ? `, load ${c.load.join(' / ')}` : ''}`);
  const r = u.ram || {};
  if (r.pct !== null && r.pct !== undefined) lines.push(`RAM: ${(r.used_mb / 1024).toFixed(1)} / ${(r.total_mb / 1024).toFixed(1)} GB (${Math.round(r.pct)} %)`);
  lines.push('Whole machine, not only the workbench. Green < 70 %, orange < 90 %, red above. Click: Resources.');
  return lines.join('\n');
}
