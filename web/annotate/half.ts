/**
 * IEEE half-float helpers (DOM-free: used on the main thread and in the case-prep worker).
 * The CT is displayed and cached as r16float: integers are exact for |HU| <= 2048 and within
 * 1 HU above that (steps of 2 up to 4096).
 */
const F32 = new Float32Array(1), U32 = new Uint32Array(F32.buffer);

export function toHalfBits(v: number): number {
  F32[0] = v;
  const x = U32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  mant += 0x1000;
  if (mant & 0x800000) { mant = 0; exp++; if (exp >= 31) return sign | 0x7c00; }
  return sign | (exp << 10) | (mant >>> 13);
}

export function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >>> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

let table: Uint16Array | null = null;
/** Half bits for every int16, indexed by the int16's raw 16 bits (v & 0xffff). */
export function int16ToHalfTable(): Uint16Array {
  if (!table) {
    table = new Uint16Array(65536);
    for (let i = -32768; i < 32768; i++) table[i & 0xffff] = toHalfBits(i);
  }
  return table;
}
