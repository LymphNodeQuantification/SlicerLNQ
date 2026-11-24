/**
 * Typed, streaming NRRD reader for LNQ Annotate.
 *
 * SlicerLive's render/nrrd.ts converts every volume to Float32 and holds the compressed bytes,
 * the inflated bytes and the f32 copy at once (~1.2 GB peak for a 512x512x700 CT). Here the
 * gzip body is streamed through DecompressionStream straight into ONE preallocated typed array
 * of the file's own type (Int16 CT, Uint16 residual codes, Uint8 labels), so peak memory is the
 * output array plus a few network chunks. Candidate for upstreaming to SlicerLive (plan, Phase C).
 */
import { authFetch } from "./auth.ts";
export type Typed = Int16Array | Uint16Array | Uint8Array;

export interface TypedNrrd {
  data: Typed;
  type: "int16" | "uint16" | "uint8";
  dims: [number, number, number];
  /** Row-major 4x4 ijk -> RAS (NRRD LPS converted, the same formula as render/nrrd.ts). */
  ijkToRAS: number[];
  /** Raw header fields (lower-cased keys). */
  fields: Record<string, string>;
}

const TYPES: Record<string, TypedNrrd["type"]> = {
  "short": "int16", "short int": "int16", "signed short": "int16", "signed short int": "int16", "int16": "int16", "int16_t": "int16",
  "ushort": "uint16", "unsigned short": "uint16", "unsigned short int": "uint16", "uint16": "uint16", "uint16_t": "uint16",
  "uchar": "uint8", "unsigned char": "uint8", "uint8": "uint8", "uint8_t": "uint8",
};

function parseVectors(s?: string): number[][] {
  const out: number[][] = [];
  if (!s) return out;
  const re = /\(([^)]*)\)/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(s))) out.push(m[1].split(",").map(Number));
  return out;
}

export function ijkToRASFromFields(f: Record<string, string>): number[] {
  const dir = parseVectors(f["space directions"]);
  const org = parseVectors(f["space origin"] ?? "(0,0,0)")[0] ?? [0, 0, 0];
  const space = (f["space"] ?? "left-posterior-superior").toLowerCase();
  const s = space.startsWith("right") ? [1, 1, 1] : [-1, -1, 1];
  const c = dir.length === 3 ? dir : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  return [
    s[0] * c[0][0], s[0] * c[1][0], s[0] * c[2][0], s[0] * org[0],
    s[1] * c[0][1], s[1] * c[1][1], s[1] * c[2][1], s[1] * org[1],
    s[2] * c[0][2], s[2] * c[1][2], s[2] * c[2][2], s[2] * org[2],
    0, 0, 0, 1,
  ];
}

/** Fetch and decode an NRRD (raw or gzip) into a typed array of its own type. */
export async function fetchTypedNrrd(url: string, onBytes?: (n: number) => void): Promise<TypedNrrd> {
  const res = await authFetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  // 1. read until the blank line that ends the header
  let head = new Uint8Array(0);
  let end = -1;
  while (end < 0) {
    const { value, done } = await reader.read();
    if (done) throw new Error(`${url}: no NRRD header terminator`);
    onBytes?.(value.length);
    const merged = new Uint8Array(head.length + value.length);
    merged.set(head); merged.set(value, head.length);
    head = merged;
    for (let i = Math.max(0, head.length - value.length - 1); i + 1 < head.length; i++) {
      if (head[i] === 0x0a && head[i + 1] === 0x0a) { end = i + 2; break; }
    }
  }
  const text = new TextDecoder("latin1").decode(head.subarray(0, end));
  const lines = text.split("\n");
  if (!lines[0].startsWith("NRRD")) throw new Error(`${url}: not an NRRD`);
  const f: Record<string, string> = {};
  for (const ln of lines.slice(1)) {
    if (!ln || ln.startsWith("#")) continue;
    const m = ln.match(/^([^:]+):=?\s*(.*)$/);
    if (m) f[m[1].trim().toLowerCase()] = m[2].trim();
  }
  const type = TYPES[(f["type"] ?? "").toLowerCase()];
  if (!type) throw new Error(`${url}: unsupported NRRD type "${f["type"]}"`);
  const sizes = (f["sizes"] ?? "").split(/\s+/).map(Number);
  if (sizes.length !== 3) throw new Error(`${url}: need a 3D NRRD`);
  const dims = sizes as [number, number, number];
  const n = dims[0] * dims[1] * dims[2];
  const bpp = type === "uint8" ? 1 : 2;
  if ((f["endian"] ?? "little").toLowerCase() === "big" && bpp > 1) throw new Error(`${url}: big-endian unsupported`);
  const out = new Uint8Array(n * bpp);
  let off = 0;
  const put = (chunk: Uint8Array) => {
    const take = Math.min(chunk.length, out.length - off);
    out.set(chunk.subarray(0, take), off);
    off += take;
  };
  const rest = head.subarray(end);
  const enc = (f["encoding"] ?? "raw").toLowerCase();
  if (enc === "raw") {
    put(rest);
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      onBytes?.(value.length);
      put(value);
    }
  } else if (enc === "gzip" || enc === "gz") {
    const ds = new DecompressionStream("gzip");
    const w = ds.writable.getWriter();
    const pump = (async () => {
      if (rest.length) await w.write(rest);
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        onBytes?.(value.length);
        await w.write(value);
      }
      await w.close();
    })();
    const r = ds.readable.getReader();
    for (;;) {
      const { value, done } = await r.read();
      if (done) break;
      put(value);
    }
    await pump;
  } else {
    throw new Error(`${url}: unsupported encoding ${enc}`);
  }
  if (off < out.length) throw new Error(`${url}: short data (${off} < ${out.length})`);
  const data: Typed = type === "int16" ? new Int16Array(out.buffer)
    : type === "uint16" ? new Uint16Array(out.buffer) : out;
  return { data, type, dims, ijkToRAS: ijkToRASFromFields(f), fields: f };
}
