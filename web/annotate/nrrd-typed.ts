/**
 * Typed, streaming NRRD reader for LNQ Annotate.
 *
 * SlicerLive's render/nrrd.ts converts every volume to Float32 and holds the compressed bytes,
 * the inflated bytes and the f32 copy at once (~1.2 GB peak for a 512x512x700 CT). Here the
 * gzip body is streamed through DecompressionStream to a sink chunk by chunk: the default sink
 * fills ONE preallocated typed array of the file's own type (Int16 CT, Uint16 residual codes,
 * Uint8 labels); the case-prep worker's sinks convert on the fly instead (CT -> half floats,
 * probability codes -> sparse), so the dense volume never exists at all. Peak memory is the
 * output plus a few network chunks. Candidate for upstreaming to SlicerLive (plan, Phase C).
 *
 * DOM-free (also runs in the prep worker).
 */
import { authFetch } from "./auth.ts";
export type Typed = Int16Array | Uint16Array | Uint8Array;

export interface NrrdHeader {
  type: "int16" | "uint16" | "uint8";
  dims: [number, number, number];
  /** Row-major 4x4 ijk -> RAS (NRRD LPS converted, the same formula as render/nrrd.ts). */
  ijkToRAS: number[];
  /** Raw header fields (lower-cased keys). */
  fields: Record<string, string>;
}

export interface TypedNrrd extends NrrdHeader {
  data: Typed;
}

/** Receives the header, then the decoded (decompressed) data bytes in order, in any chunking. */
export interface NrrdSink {
  begin(h: NrrdHeader): void;
  data(bytes: Uint8Array): void;
}

const TYPES: Record<string, NrrdHeader["type"]> = {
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

export const voxelsOf = (h: NrrdHeader) => h.dims[0] * h.dims[1] * h.dims[2];
export const bytesPerVoxel = (h: NrrdHeader) => (h.type === "uint8" ? 1 : 2);

/** Parse an NRRD byte stream (raw or gzip): the header, then the data, to `sink`. */
export async function readNrrd(body: ReadableStream<Uint8Array<ArrayBuffer>>, label: string, sink: NrrdSink,
  onBytes?: (n: number) => void): Promise<NrrdHeader> {
  const reader = body.getReader();
  // 1. read until the blank line that ends the header
  let head = new Uint8Array(0);
  let end = -1;
  while (end < 0) {
    const { value, done } = await reader.read();
    if (done) throw new Error(`${label}: no NRRD header terminator`);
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
  if (!lines[0].startsWith("NRRD")) throw new Error(`${label}: not an NRRD`);
  const f: Record<string, string> = {};
  for (const ln of lines.slice(1)) {
    if (!ln || ln.startsWith("#")) continue;
    const m = ln.match(/^([^:]+):=?\s*(.*)$/);
    if (m) f[m[1].trim().toLowerCase()] = m[2].trim();
  }
  const type = TYPES[(f["type"] ?? "").toLowerCase()];
  if (!type) throw new Error(`${label}: unsupported NRRD type "${f["type"]}"`);
  const sizes = (f["sizes"] ?? "").split(/\s+/).map(Number);
  if (sizes.length !== 3) throw new Error(`${label}: need a 3D NRRD`);
  const h: NrrdHeader = { type, dims: sizes as [number, number, number], ijkToRAS: ijkToRASFromFields(f), fields: f };
  if ((f["endian"] ?? "little").toLowerCase() === "big" && type !== "uint8") throw new Error(`${label}: big-endian unsupported`);
  sink.begin(h);
  const rest = head.subarray(end);
  const enc = (f["encoding"] ?? "raw").toLowerCase();
  if (enc === "raw") {
    if (rest.length) sink.data(rest);
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      onBytes?.(value.length);
      sink.data(value);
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
      sink.data(value);
    }
    await pump;
  } else {
    throw new Error(`${label}: unsupported encoding ${enc}`);
  }
  return h;
}

/** The default sink: the whole volume in one typed array of the file's own type. */
export class DenseSink implements NrrdSink {
  private out = new Uint8Array(0);
  private off = 0;
  header: NrrdHeader | null = null;
  begin(h: NrrdHeader) { this.header = h; this.out = new Uint8Array(voxelsOf(h) * bytesPerVoxel(h)); }
  data(chunk: Uint8Array) {
    const take = Math.min(chunk.length, this.out.length - this.off);
    this.out.set(chunk.subarray(0, take), this.off);
    this.off += take;
  }
  result(label: string): TypedNrrd {
    const h = this.header!;
    if (this.off < this.out.length) throw new Error(`${label}: short data (${this.off} < ${this.out.length})`);
    const data: Typed = h.type === "int16" ? new Int16Array(this.out.buffer)
      : h.type === "uint16" ? new Uint16Array(this.out.buffer) : this.out;
    return { ...h, data };
  }
}

/** Decode a fetched (or cached) NRRD response into a typed array of its own type. */
export async function parseTypedNrrd(res: Response, label: string, onBytes?: (n: number) => void): Promise<TypedNrrd> {
  if (!res.body) throw new Error(`${label}: empty response`);
  const sink = new DenseSink();
  await readNrrd(res.body, label, sink, onBytes);
  return sink.result(label);
}

/** Fetch and decode an NRRD (raw or gzip) into a typed array of its own type. */
export async function fetchTypedNrrd(url: string, onBytes?: (n: number) => void): Promise<TypedNrrd> {
  const res = await authFetch(url);
  if (!res.ok || !res.body) throw new Error(`${url}: HTTP ${res.status}`);
  return parseTypedNrrd(res, url, onBytes);
}
