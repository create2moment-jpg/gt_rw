// @ts-check
/**
 * Per-frame tensor bundle: the idx JSON plus the blob ArrayBuffer, exposing typed-array views by
 * name. f16 tensors are decoded to Float32Array on first access (and cached).
 * Missing tensors return null (capture level dependent); unknown tensors are kept and listed.
 */
import { decodeF16 } from './f16.js';

/** @typedef {'u8' | 'i32' | 'f16' | 'f32'} DType */
/** @typedef {{dtype: DType, shape: number[], offset: number, nbytes: number}} TensorEntry */
/** @typedef {{byte_order?: string, tensors: Record<string, TensorEntry>}} TensorIndex */
/** @typedef {Float32Array | Int32Array | Uint8Array} TypedView */

export const DTYPE_BYTES = /** @type {Record<DType, number>} */ ({ u8: 1, i32: 4, f16: 2, f32: 4 });

const LITTLE_ENDIAN_HOST = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** @param {number[]} shape */
export function numel(shape) {
  let n = 1;
  for (const d of shape) n *= d;
  return n;
}

/** Row-major strides in elements. @param {number[]} shape */
export function strides(shape) {
  const s = new Array(shape.length);
  let acc = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    s[i] = acc;
    acc *= shape[i];
  }
  return s;
}

export class TensorBundle {
  /**
   * @param {TensorIndex} idx
   * @param {ArrayBuffer} buffer
   */
  constructor(idx, buffer) {
    this.idx = idx && idx.tensors ? idx : { tensors: {} };
    this.buffer = buffer;
    this.littleEndian = !this.idx.byte_order || this.idx.byte_order === 'little';
    /** @type {Map<string, TypedView>} */
    this.cache = new Map();
  }

  /** @param {string} name */
  has(name) {
    return Object.prototype.hasOwnProperty.call(this.idx.tensors, name);
  }

  names() {
    return Object.keys(this.idx.tensors);
  }

  /** @param {string} name @returns {number[] | null} */
  shape(name) {
    const e = this.idx.tensors[name];
    return e ? e.shape.slice() : null;
  }

  /** @param {string} name @returns {TensorEntry | null} */
  entry(name) {
    return this.idx.tensors[name] || null;
  }

  /**
   * Typed view of the whole tensor (null when absent).
   * @param {string} name
   * @returns {TypedView | null}
   */
  get(name) {
    const cached = this.cache.get(name);
    if (cached) return cached;
    const e = this.idx.tensors[name];
    if (!e) return null;
    const view = this._makeView(name, e);
    this.cache.set(name, view);
    return view;
  }

  /**
   * @param {string} name @param {TensorEntry} e
   * @returns {TypedView}
   */
  _makeView(name, e) {
    const bpe = DTYPE_BYTES[e.dtype];
    if (!bpe) throw new Error(`tensor ${name}: unsupported dtype ${e.dtype}`);
    const n = numel(e.shape);
    if (n * bpe !== e.nbytes) throw new Error(`tensor ${name}: nbytes ${e.nbytes} != ${n}*${bpe}`);
    if (e.offset < 0 || e.offset + e.nbytes > this.buffer.byteLength) {
      throw new Error(`tensor ${name}: range [${e.offset}, ${e.offset + e.nbytes}) outside blob of ${this.buffer.byteLength} bytes`);
    }
    const needSwap = bpe > 1 && this.littleEndian !== LITTLE_ENDIAN_HOST;
    const aligned = e.offset % bpe === 0;
    // Copy when misaligned or byte-swapping is needed; otherwise zero-copy view.
    const src = !aligned || needSwap ? this.buffer.slice(e.offset, e.offset + e.nbytes) : this.buffer;
    const off = src === this.buffer ? e.offset : 0;
    if (needSwap) swapBytes(new Uint8Array(src), bpe);
    switch (e.dtype) {
      case 'u8':
        return new Uint8Array(this.buffer, e.offset, n);
      case 'i32':
        return new Int32Array(src, off, n);
      case 'f32':
        return new Float32Array(src, off, n);
      case 'f16':
        return decodeF16(new Uint16Array(src, off, n));
      default:
        throw new Error(`tensor ${name}: unsupported dtype`);
    }
  }

  /**
   * Element at a multi-index; null when the tensor is absent.
   * @param {string} name
   * @param {...number} index
   * @returns {number | null}
   */
  at(name, ...index) {
    const v = this.get(name);
    const e = this.idx.tensors[name];
    if (!v || !e) return null;
    const st = strides(e.shape);
    let off = 0;
    for (let i = 0; i < index.length; i++) off += index[i] * st[i];
    return v[off];
  }

  /**
   * Contiguous sub-block for leading indices, e.g. sub('q.layer.center', l, n) -> Float32Array(3).
   * @param {string} name
   * @param {...number} lead
   * @returns {TypedView | null}
   */
  sub(name, ...lead) {
    const v = this.get(name);
    const e = this.idx.tensors[name];
    if (!v || !e) return null;
    const st = strides(e.shape);
    let off = 0;
    for (let i = 0; i < lead.length; i++) {
      if (lead[i] < 0 || lead[i] >= e.shape[i]) return null;
      off += lead[i] * st[i];
    }
    const len = lead.length === 0 ? v.length : st[lead.length - 1];
    return v.subarray(off, off + len);
  }

  /** Validation problems (empty list = OK). */
  validate() {
    /** @type {string[]} */
    const problems = [];
    for (const name of this.names()) {
      try {
        this.get(name);
      } catch (err) {
        problems.push(String(/** @type {any} */ (err).message || err));
      }
    }
    return problems;
  }
}

/** In-place byte swap. @param {Uint8Array} bytes @param {number} width */
function swapBytes(bytes, width) {
  for (let i = 0; i + width <= bytes.length; i += width) {
    for (let a = i, b = i + width - 1; a < b; a++, b--) {
      const t = bytes[a];
      bytes[a] = bytes[b];
      bytes[b] = t;
    }
  }
}

/**
 * Pack named tensors into an idx + blob with 8-byte aligned offsets (mock backend and tests).
 * @param {Array<{name: string, dtype: DType, shape: number[], data: ArrayLike<number>}>} items
 * @returns {{idx: TensorIndex, buffer: ArrayBuffer}}
 */
export function packTensors(items) {
  /** @type {Record<string, TensorEntry>} */
  const tensors = {};
  let offset = 0;
  for (const it of items) {
    const nbytes = numel(it.shape) * DTYPE_BYTES[it.dtype];
    tensors[it.name] = { dtype: it.dtype, shape: it.shape.slice(), offset, nbytes };
    offset += nbytes;
    offset = Math.ceil(offset / 8) * 8;
  }
  const buffer = new ArrayBuffer(offset);
  for (const it of items) {
    const e = tensors[it.name];
    const n = numel(it.shape);
    switch (it.dtype) {
      case 'u8': new Uint8Array(buffer, e.offset, n).set(it.data); break;
      case 'i32': new Int32Array(buffer, e.offset, n).set(it.data); break;
      case 'f32': new Float32Array(buffer, e.offset, n).set(it.data); break;
      case 'f16': new Uint16Array(buffer, e.offset, n).set(it.data); break; // data must already be f16 bits
      default: break;
    }
  }
  return { idx: { byte_order: 'little', tensors }, buffer };
}
