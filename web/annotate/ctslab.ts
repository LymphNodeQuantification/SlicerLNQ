/**
 * LNQ CT slabs (codec lnq-ctslab-1): the CT cut into 16-slice slabs, each its own gzip member
 * and decodable alone, so the browser can range-fetch slabs in any order and show each one as it
 * arrives (Steve, 2026-12-26). Written by web/worker/ct_slabs.py, which documents the codec:
 * per slab, the difference from the slice below, the JPEG-LS MED predictor within the slice,
 * zigzag, low bytes then high bytes, gzip. Lossless (int16 arithmetic wraps on both sides).
 *
 * decodeSlab writes half floats (the CT texture's format) straight from the residuals; the
 * encoder here exists for the unit tests (web/test/annotate/clusters.test.ts style).
 */
import { int16ToHalfTable } from "./half.ts";

export interface CtSlabs {
  file: string;
  codec: "lnq-ctslab-1";
  slab: number;
  dims: [number, number, number];
  /** Slab k is bytes [offsets[k], offsets[k + 1]) of the file. */
  offsets: number[];
  size: number;
  sha256: string;
  range: [number, number];
  source_size?: number;
}

export const CODEC = "lnq-ctslab-1";
export const slabCount = (s: CtSlabs) => s.offsets.length - 1;
/** The slices of slab k: [z0, z1). */
export const slabZ = (s: CtSlabs, k: number): [number, number] => [k * s.slab, Math.min(s.dims[2], (k + 1) * s.slab)];

/** Gunzip one member (the browser's own decompressor). */
export async function inflate(member: Uint8Array): Promise<Uint8Array> {
  const out = new Response(new Blob([member as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip")));
  return new Uint8Array(await out.arrayBuffer());
}

let halfTable: Uint16Array | null = null;

/** One slab's inflated bytes -> its voxels as half-float bits, into `out` (nx*ny*(z1-z0) long).
 *  Returns the HU range of the slab. */
export function decodeSlab(bytes: Uint8Array, nx: number, ny: number, nz: number, out: Uint16Array): [number, number] {
  const sv = nx * ny, n = sv * nz;
  if (bytes.length !== 2 * n) throw new Error(`CT slab: ${bytes.length} bytes, expected ${2 * n}`);
  if (out.length < n) throw new Error("CT slab: output too small");
  const T = halfTable ??= int16ToHalfTable();
  const D = new Int32Array(sv);          // this slice's differences, in raster order (neighbours are earlier)
  const prev = new Int32Array(sv);       // the slice below, as values
  let lo = 32767, hi = -32768;
  for (let z = 0; z < nz; z++) {
    const base = z * sv, first = z === 0;
    for (let y = 0; y < ny; y++) {
      const row = y * nx;
      // the residuals of this row -> differences D (the predictor's edge rules first, then MED)
      for (let x = 0; x < nx; x++) {
        const i = row + x, j = base + i;
        const u = bytes[j] | (bytes[n + j] << 8);
        const r = (u >>> 1) ^ -(u & 1);
        let p: number;
        if (x === 0) p = y ? D[i - nx] : 0;
        else if (y === 0) p = D[i - 1];
        else {
          const a = D[i - 1], b = D[i - nx], c = D[i - nx - 1];
          p = a > b ? (c >= a ? b : c <= b ? a : a + b - c) : (c >= b ? a : c <= a ? b : a + b - c);
        }
        D[i] = ((p + r) << 16) >> 16;
      }
      // differences -> values (plus the slice below) -> half floats
      for (let i = row, j = base + row, e = row + nx; i < e; i++, j++) {
        const v = first ? D[i] : ((D[i] + prev[i]) << 16) >> 16;
        prev[i] = v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        out[j] = T[v & 0xffff];
      }
    }
  }
  return [lo, hi];
}

/** The encoder (the unit tests; ct_slabs.py is the production one): int16 voxels -> the
 *  uncompressed byte planes of one slab. */
export function encodeSlabPlanes(v: Int16Array, nx: number, ny: number, nz: number): Uint8Array {
  const sv = nx * ny, n = sv * nz, out = new Uint8Array(2 * n);
  const w = (a: number) => (a << 16) >> 16;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const j = z * sv + y * nx + x;
    const dAt = (zz: number, yy: number, xx: number) => {
      const k = zz * sv + yy * nx + xx;
      return zz === 0 ? v[k] : w(v[k] - v[k - sv]);
    };
    const d = dAt(z, y, x);
    let p: number;
    if (y === 0) p = x ? dAt(z, y, x - 1) : 0;
    else if (x === 0) p = dAt(z, y - 1, x);
    else {
      const a = dAt(z, y, x - 1), b = dAt(z, y - 1, x), c = dAt(z, y - 1, x - 1);
      const mx = Math.max(a, b), mn = Math.min(a, b);
      p = c >= mx ? mn : c <= mn ? mx : a + b - c;
    }
    const r = w(d - p);
    const u = ((r << 1) ^ (r >> 15)) & 0xffff;
    out[j] = u & 0xff;
    out[n + j] = u >> 8;
  }
  return out;
}
