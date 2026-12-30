// @ts-check
/**
 * Minimal browser test runner (no dependencies): describe / it / expect, async tests,
 * results rendered into #results and exposed as window.__testResults for automation.
 */

/** @typedef {{suite: string, name: string, ok: boolean, error?: string, ms: number}} Result */

/** @type {Array<{suite: string, name: string, fn: () => any}>} */
const queue = [];
let currentSuite = '';

/** @param {string} name @param {() => void} fn */
export function describe(name, fn) {
  const prev = currentSuite;
  currentSuite = prev ? `${prev} > ${name}` : name;
  try {
    fn();
  } finally {
    currentSuite = prev;
  }
}

/** @param {string} name @param {() => any} fn */
export function it(name, fn) {
  queue.push({ suite: currentSuite, name, fn });
}

/** @param {any} v */
function show(v) {
  try {
    if (v instanceof Float32Array || v instanceof Int32Array || v instanceof Uint8Array || v instanceof Uint16Array) return `${v.constructor.name}[${Array.from(v).join(',')}]`;
    return JSON.stringify(v);
  } catch {
    return String(v);
  }
}

/** @param {any} a @param {any} b @returns {boolean} */
function deepEqual(a, b) {
  if (Object.is(a, b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
  if (ArrayBuffer.isView(a) && ArrayBuffer.isView(b)) {
    const x = /** @type {any} */ (a), y = /** @type {any} */ (b);
    if (x.length !== y.length) return false;
    for (let i = 0; i < x.length; i++) if (!Object.is(x[i], y[i])) return false;
    return true;
  }
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const ka = Object.keys(a), kb = Object.keys(b);
  if (ka.length !== kb.length) return false;
  return ka.every((k) => deepEqual(a[k], b[k]));
}

/** @param {any} actual */
export function expect(actual) {
  const fail = (/** @type {string} */ msg) => { throw new Error(msg); };
  return {
    /** @param {any} exp */
    toBe(exp) { if (!Object.is(actual, exp)) fail(`expected ${show(actual)} to be ${show(exp)}`); },
    /** @param {any} exp */
    toEqual(exp) { if (!deepEqual(actual, exp)) fail(`expected ${show(actual)} to equal ${show(exp)}`); },
    /** @param {number} exp @param {number} [eps] */
    toBeCloseTo(exp, eps = 1e-6) { if (!(Math.abs(actual - exp) <= eps)) fail(`expected ${actual} to be within ${eps} of ${exp}`); },
    toBeTruthy() { if (!actual) fail(`expected ${show(actual)} to be truthy`); },
    toBeFalsy() { if (actual) fail(`expected ${show(actual)} to be falsy`); },
    toBeNull() { if (actual !== null) fail(`expected ${show(actual)} to be null`); },
    /** @param {number} n */
    toBeGreaterThan(n) { if (!(actual > n)) fail(`expected ${actual} > ${n}`); },
    /** @param {number} n */
    toBeLessThan(n) { if (!(actual < n)) fail(`expected ${actual} < ${n}`); },
    /** @param {any} item */
    toContain(item) { if (!(actual && actual.includes && actual.includes(item))) fail(`expected ${show(actual)} to contain ${show(item)}`); },
    /** @param {RegExp | string} [re] */
    toThrow(re) {
      let threw = false;
      try { actual(); } catch (e) {
        threw = true;
        const m = String(/** @type {any} */ (e).message || e);
        if (re && !(typeof re === 'string' ? m.includes(re) : re.test(m))) fail(`threw "${m}", expected ${re}`);
      }
      if (!threw) fail('expected function to throw');
    },
    /** @param {string} [name] */
    async toReject(name) {
      let threw = false;
      try { await actual; } catch (e) {
        threw = true;
        if (name && /** @type {any} */ (e).name !== name) fail(`rejected with ${/** @type {any} */ (e).name}, expected ${name}`);
      }
      if (!threw) fail('expected promise to reject');
    },
  };
}

/**
 * Run all queued tests and render the report.
 * @param {HTMLElement} out
 * @returns {Promise<Result[]>}
 */
export async function run(out) {
  /** @type {Result[]} */
  const results = [];
  for (const t of queue) {
    const t0 = performance.now();
    document.title = `running ${results.length + 1}/${queue.length}: ${t.suite} > ${t.name}`;   // a test that never ends is named by it
    try {
      await t.fn();
      results.push({ suite: t.suite, name: t.name, ok: true, ms: performance.now() - t0 });
    } catch (e) {
      results.push({ suite: t.suite, name: t.name, ok: false, error: String(/** @type {any} */ (e) && /** @type {any} */ (e).stack ? /** @type {any} */ (e).stack : e), ms: performance.now() - t0 });
    }
  }
  const failed = results.filter((r) => !r.ok);
  out.textContent = '';
  const sum = document.createElement('div');
  sum.className = failed.length ? 'summary fail' : 'summary pass';
  sum.textContent = `${results.length - failed.length} / ${results.length} passed${failed.length ? ` — ${failed.length} FAILED` : ''}`;
  out.append(sum);
  let suite = null;
  for (const r of results) {
    if (r.suite !== suite) {
      suite = r.suite;
      const hdr = document.createElement('h3');
      hdr.textContent = suite;
      out.append(hdr);
    }
    const row = document.createElement('div');
    row.className = r.ok ? 'ok' : 'bad';
    row.textContent = `${r.ok ? '✓' : '✗'} ${r.name} (${r.ms.toFixed(1)} ms)`;
    if (!r.ok) {
      const pre = document.createElement('pre');
      pre.textContent = r.error || '';
      row.append(pre);
    }
    out.append(row);
  }
  document.title = `${failed.length ? 'FAIL' : 'PASS'} ${results.length - failed.length}/${results.length} · frontend tests`;
  /** @type {any} */ (window).__testResults = { total: results.length, failed: failed.length, results };
  return results;
}
