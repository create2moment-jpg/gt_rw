// Frame-switch stability probe, browser side (companion of perf_frame_switch.py).
// Paste into the workbench page's console (or run through a browser automation `evaluate`) while it shows the
// run, then:  await frameSwitchProbe({ run: 'real_dyo_gt_tiny_test', seq: 'r0_Q807_20251007_121234' })
// It drives the real UI (keyboard events, hash changes, play button) on the Sensor Player and the Detections tab
// and measures, per switch, the time until the tab's BEV HUD shows the requested frame and the network is idle;
// p50 / p95 / max, JS heap (Chrome performance.memory), failed / aborted fetches, console errors and
// out-of-order renders (a frame shown after a later-requested frame was already shown, or a final frame that
// differs from the last request). Nothing is written anywhere; the result is returned (and logged).
/* eslint-disable no-undef */
async function frameSwitchProbe(opts = {}) {
  const run = opts.run || 'real_dyo_gt_tiny_test';
  const seq = opts.seq || 'r0_Q807_20251007_121234';
  const tabs = opts.tabs || ['player', 'detections'];
  const timeoutMs = opts.timeoutMs || 30000;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  // settle = the tab's HUD shows the target frame and no request completed for `quietMs` (timer based: a hidden
  // browser pane throttles requestAnimationFrame to ~1 Hz, which would dominate the measurement)
  const quietMs = opts.quietMs || 150;

  // ---- instrumentation (restored at the end)
  const errors = [];
  const origErr = console.error;
  console.error = (...a) => { errors.push(a.map(String).join(' ').slice(0, 300)); origErr.apply(console, a); };
  const onErr = (e) => errors.push(`window.onerror: ${e.message || e}`);
  window.addEventListener('error', onErr);
  // network: the workbench client binds fetch at start-up, so requests are observed through Resource Timing
  // (completed and aborted requests both appear; responseStatus 0 = failed / aborted / opaque)
  const net = { requests: 0, failed_or_aborted: 0, http_errors: 0, mb: 0, last: performance.now() };
  const po = new PerformanceObserver((list) => {
    for (const e of list.getEntries()) {
      if (!/\/api\/|\/artifacts\//.test(e.name)) continue;
      net.requests++; net.last = performance.now(); net.mb += (e.transferSize || e.encodedBodySize || 0) / 2 ** 20;
      if (e.responseStatus === 0) net.failed_or_aborted++; else if (e.responseStatus >= 400) net.http_errors++;
    }
  });
  po.observe({ type: 'resource', buffered: false });
  const heap = () => (performance.memory ? Math.round(performance.memory.usedJSHeapSize / 2 ** 20) : null);
  const heapSamples = [heap()];

  const hudFrame = () => {
    const huds = [...document.querySelectorAll('.bev-hud')].filter((e) => e.offsetParent !== null);
    for (const h of huds) {
      const m = /frame (\d+)/.exec(h.textContent || '');
      if (m) return Number(m[1]);
    }
    return null;
  };
  // every HUD text change, in order, for the out-of-order check
  let shown = [];
  const mo = new MutationObserver(() => { const f = hudFrame(); if (f !== null && shown[shown.length - 1] !== f) shown.push(f); });
  mo.observe(document.body, { subtree: true, childList: true, characterData: true });

  // returns the time until the tab's HUD first shows `target` (the player sets it after the point clouds are
  // loaded and drawn), then waits until the network is quiet (prefetch done) so switches do not overlap
  async function settle(target, t0 = performance.now()) {
    let hudAt = null;
    while (performance.now() - t0 < timeoutMs) {
      if (hudAt === null && hudFrame() === target) hudAt = performance.now();
      if (hudAt !== null && hudFrame() === target && performance.now() - net.last >= quietMs) return hudAt - t0;
      await sleep(5);
    }
    return null; // timeout
  }
  const key = (k, shift = false) => window.dispatchEvent(new KeyboardEvent('keydown', { key: k, shiftKey: shift, bubbles: true }));
  // hashchange is applied asynchronously: callers await go() before sending keys (else a late hash apply resets the
  // frame after the first key press, which looks like a lost key)
  const go = async (tab, frame) => { location.hash = `#/${tab}?run=${encodeURIComponent(run)}&seq=${encodeURIComponent(seq)}&frame=${frame}`; await sleep(60); };
  const stats = (v) => {
    const s = v.filter((x) => x !== null).sort((a, b) => a - b);
    const q = (p) => (s.length ? Math.round(s[Math.min(s.length - 1, Math.round(p * (s.length - 1)))]) : null);
    return { n: v.length, timeouts: v.filter((x) => x === null).length, p50: q(0.5), p95: q(0.95), max: s.length ? Math.round(s[s.length - 1]) : null };
  };

  const result = { run, seq, tabs: {} };
  try {
    const nFrames = opts.frames || 10;
    for (const tab of tabs) {
      const r = { forward: [], backward: [], random: [], held: {}, play: {} };
      await go(tab, 0);
      r.first_load_ms = await settle(0);
      for (let i = 1; i < nFrames; i++) { const t0 = performance.now(); key('ArrowRight'); r.forward.push(await settle(i, t0)); heapSamples.push(heap()); }
      for (let i = nFrames - 2; i >= 0; i--) { const t0 = performance.now(); key('ArrowLeft'); r.backward.push(await settle(i, t0)); heapSamples.push(heap()); }
      let rnd = 12345;
      for (let k = 0; k < nFrames; k++) {
        rnd = (rnd * 1103515245 + 12345) % 2 ** 31; const f = rnd % nFrames;
        const t0 = performance.now(); await go(tab, f); r.random.push(await settle(f, t0)); heapSamples.push(heap());
      }
      // held key: ArrowRight every 30 ms (key repeat), from frame 0 to the end
      await go(tab, 0); await settle(0); shown = [];
      const tHeld = performance.now();
      for (let i = 1; i < nFrames; i++) { key('ArrowRight'); await sleep(30); }
      const dHeld = await settle(nFrames - 1, tHeld);
      const order = shown.slice();
      const outOfOrder = order.filter((f, k) => k > 0 && f < order[k - 1]).length;
      r.held = { settle_ms: dHeld === null ? null : Math.round(dHeld), frames_shown: order,
                 out_of_order: outOfOrder, final_frame: hudFrame(), expected_final: nFrames - 1 };
      // play mode for 8 s from frame 0
      await go(tab, 0); await settle(0); shown = [];
      const playBtn = document.querySelector('button[aria-label="Play"]');
      if (playBtn) {
        playBtn.click(); await sleep(opts.playMs || 8000);
        const pause = document.querySelector('button[aria-label="Pause"]'); if (pause) pause.click();
        await sleep(300);
        const fin = hudFrame();
        const urlFrame = Number(new URLSearchParams(location.hash.split('?')[1] || '').get('frame'));
        await settle(urlFrame);
        r.play = { frames_shown: shown.slice(), url_frame_at_pause: urlFrame, hud_frame_at_pause: fin, hud_after_settle: hudFrame(),
                   stale_after_settle: hudFrame() !== urlFrame };
      }
      r.forward = stats(r.forward); r.backward = stats(r.backward); r.random = stats(r.random);
      result.tabs[tab] = r;
    }
  } finally {
    mo.disconnect(); po.disconnect(); console.error = origErr; window.removeEventListener('error', onErr);
  }
  result.network = { ...net, mb: Math.round(net.mb), last: undefined };
  result.console_errors = errors.slice(0, 20);
  result.console_error_count = errors.length;
  const hs = heapSamples.filter((x) => x !== null);
  result.js_heap_mb = hs.length ? { start: hs[0], max: Math.max(...hs), end: hs[hs.length - 1] } : null;
  console.log('frameSwitchProbe', JSON.stringify(result));
  return result;
}
window.frameSwitchProbe = frameSwitchProbe;
