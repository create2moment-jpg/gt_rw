// @ts-check
/**
 * IEEE 754 half-precision decoding/encoding (browsers have no Float16Array everywhere yet).
 */

/**
 * Decode one f16 bit pattern to a JS number.
 * @param {number} hbits 16-bit unsigned integer
 */
export function f16ToF32(hbits) {
  const s = hbits & 0x8000 ? -1 : 1;
  const e = (hbits >> 10) & 0x1f;
  const f = hbits & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

/** @type {Float32Array | null} */
let TABLE = null;

/** Lazily built 65536-entry lookup table (256 KiB). */
function table() {
  if (!TABLE) {
    TABLE = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) TABLE[i] = f16ToF32(i);
  }
  return TABLE;
}

/**
 * Decode a Uint16Array of f16 bit patterns into a new Float32Array.
 * @param {Uint16Array} u16
 * @returns {Float32Array}
 */
export function decodeF16(u16) {
  const t = table();
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) out[i] = t[u16[i]];
  return out;
}

const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);

/**
 * Encode a number as f16 bits (round half up on the dropped mantissa bits).
 * Used by the mock backend and tests.
 * @param {number} val
 */
export function f32ToF16(val) {
  f32buf[0] = val;
  const x = u32buf[0];
  const sign = (x >>> 16) & 0x8000;
  const rawExp = (x >>> 23) & 0xff;
  let mant = x & 0x7fffff;
  if (rawExp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  const exp = rawExp - 127 + 15;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    if (mant & 0x1000) mant += 0x2000;
    return sign | (mant >>> 13);
  }
  let hb = sign | (exp << 10) | (mant >>> 13);
  if (mant & 0x1000) hb += 1; // may carry into the exponent, which is the correct rounding
  return hb;
}

/**
 * Encode an array of numbers into a Uint16Array of f16 bits.
 * @param {ArrayLike<number>} xs
 */
export function encodeF16(xs) {
  const out = new Uint16Array(xs.length);
  for (let i = 0; i < xs.length; i++) out[i] = f32ToF16(xs[i]);
  return out;
}
