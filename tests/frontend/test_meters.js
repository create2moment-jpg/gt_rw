// @ts-check
/** Top-bar load meters (js/core/meters.js). */
import { describe, it, expect } from './runner.js';

/** @param {string} base */
export async function register(base) {
  const M = await import(base + 'js/core/meters.js');
  describe('meters', () => {
    it('colours by level', () => {
      expect(M.level(12)).toBe('ok');
      expect(M.level(70)).toBe('busy');
      expect(M.level(95)).toBe('high');
      expect(M.level(null)).toBe('none');
    });
    it('shows GPU meters only when there is a GPU', () => {
      expect(M.meters({ summary: { cpu_pct: 33.4, gpu_pct: null, vram_pct: null } }).map((/** @type {any} */ m) => m.key).join()).toBe('cpu');
      const ms = M.meters({ summary: { cpu_pct: 10, gpu_pct: 97, vram_pct: 61.2 } });
      expect(ms.map((/** @type {any} */ m) => `${m.label}:${m.pct}:${m.level}`).join()).toBe('CPU:10:ok,GPU:97:high,VRAM:61:ok');
      expect(M.meters(null).length).toBe(0);
    });
    it('explains every GPU, CPU and RAM on hover', () => {
      const t = M.details({ gpus: [{ index: 0, name: 'RTX A6000', util_pct: 97, mem_used_mb: 30720, mem_total_mb: 49140, mem_pct: 62.5, temp_c: 71, power_w: 280, power_limit_w: 300 }],
        cpu: { pct: 40, cores: 32, load: [8.1, 7.9, 6.2] }, ram: { pct: 50, used_mb: 65536, total_mb: 131072 } });
      expect(t.includes('GPU 0 RTX A6000: 97 % busy, memory 30.0 / 48.0 GB (63 %), 71 °C, 280 / 300 W')).toBe(true);
      expect(t.includes('CPU: 40 % of 32 cores, load 8.1 / 7.9 / 6.2')).toBe(true);
      expect(t.includes('RAM: 64.0 / 128.0 GB (50 %)')).toBe(true);
      expect(M.details({ gpus: [], gpu_error: 'no NVIDIA GPU', cpu: {}, ram: {} }).includes('GPU: no NVIDIA GPU')).toBe(true);
    });
  });
}
