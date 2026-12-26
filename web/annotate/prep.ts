/**
 * Case preparation: turn a case's downloads into exactly what the viewer needs, once, and keep
 * the result in the browser's Cache Storage, so opening it (above all "Save & next" into a case
 * prepared in the background) is a disk read instead of a download plus seconds of decoding.
 *
 *   CT          gzip NRRD int16 (~190 MB) -> raw half floats (r16float texture data, ~360 MB)
 *               + a small JSON (dims, ijkToRAS, HU range); or, when the payload has them, LNQ CT
 *               slabs (annotate/ctslab.ts, ~110 MB): the case being opened fetches them by range
 *               requests in any order and shows each as it arrives (fetchCtSlabs); the next case
 *               reads the file straight through. The prepared data is the same either way.
 *   q-<model>   gzip NRRD uint16 codes, dense (~360 MB decoded, mostly zeros) -> the sparse
 *               index/code arrays the editor uses (typically well under 10 MB)
 *
 * The NRRD is decoded straight into the converter chunk by chunk (nrrd-typed.ts sinks), so the
 * dense volume never exists. DOM-free: runs in lnq-annotate-prep-browser.ts (a Web Worker).
 *
 * Cache keys live under <origin>/lnq-prep/ and carry the content's identity (CT byte size,
 * payload sha256), so /annotate/ and /annotate-dev/ share them and a regenerated payload is a new
 * key. A Cache entry is only written when its body completes, so an interrupted preparation (the
 * page navigated away) leaves nothing half-written behind.
 */
import { type NrrdHeader, type NrrdSink, readNrrd, voxelsOf } from "./nrrd-typed.ts";
import { int16ToHalfTable } from "./half.ts";
import { SparseCodes } from "./residual.ts";
import { CODEC, type CtSlabs, decodeSlab, inflate, slabCount, slabZ } from "./ctslab.ts";

export const PREP_CACHE = "lnq-annotate-prep-v1";
/** Caches of earlier app versions, deleted on start (the old CT cache was never read back). */
export const OLD_CACHES = ["lnq-annotate-ct-v1"];
const PREFIX = "/lnq-prep/v1/";

export interface CtInfo { dims: [number, number, number]; ijkToRAS: number[]; range: [number, number] }
export interface PrepItem {
  kind: "ct" | "q";
  /** Absolute URL of the NRRD to download. */
  url: string;
  /** Cache key of the prepared data (and, for the CT, `${key}.json` holds its CtInfo). */
  key: string;
  label: string;
  /** Expected compressed size, for progress (optional). */
  size?: number;
  /** The CT as LNQ CT slabs (url is then the slab file). */
  slabs?: CtSlabs;
  ijkToRAS?: number[];
}

interface MetaLike {
  ct: { url: string; size: number; slabs?: CtSlabs };
  grid?: { ijkToRAS: number[] };
  models: { bit: number; model: string; anatomy: string; file: string; size?: number; sha256?: string }[];
}

/** The prepared items of one case, CT first, then the models in bit order. */
export function caseItems(origin: string, appBase: string, payloadBase: string, caseId: string, meta: MetaLike): PrepItem[] {
  const root = `${origin}${PREFIX}${encodeURIComponent(caseId)}/`;
  // the key names the CT by its NRRD's size either way: the prepared half floats are identical
  const s = meta.ct.slabs?.codec === CODEC ? meta.ct.slabs : undefined;
  const ctUrl = s ? new URL(`${payloadBase}/${caseId}/${s.file}`, appBase).href : new URL(meta.ct.url.replace(/^\//, ""), appBase).href;
  const items: PrepItem[] = [{ kind: "ct", url: ctUrl, key: `${root}ct-${meta.ct.size}.f16`, label: "CT", size: s ? s.size : meta.ct.size,
    slabs: s, ijkToRAS: meta.grid?.ijkToRAS }];
  for (const m of [...meta.models].sort((a, b) => a.bit - b.bit)) {
    items.push({ kind: "q", url: new URL(`${payloadBase}/${caseId}/${m.file}`, appBase).href,
      key: `${root}${m.model}-${(m.sha256 ?? `size${m.size ?? 0}`).slice(0, 16)}.sparse`, label: `${m.anatomy} model`, size: m.size });
  }
  return items;
}

export const caseOfKey = (key: string) => {
  const p = new URL(key).pathname;
  return p.startsWith(PREFIX) ? decodeURIComponent(p.slice(PREFIX.length).split("/")[0]) : null;
};

// ── sinks ─────────────────────────────────────────────────────────────────────────

/** int16 CT bytes -> half-float bits: kept in one array (`keep`), and/or handed on chunk by chunk
 *  (`emit`, each chunk its own copy, for streaming into the cache). */
export class HalfSink implements NrrdSink {
  out: Uint16Array | null = null;
  header: NrrdHeader | null = null;
  lo = Infinity;
  hi = -Infinity;
  private pos = 0;
  private carry = -1;
  private readonly T = int16ToHalfTable();
  constructor(private emit?: (chunk: Uint16Array) => void, private keep = !emit) {}
  begin(h: NrrdHeader) {
    if (h.type !== "int16") throw new Error(`CT is ${h.type}, expected int16`);
    this.header = h;
    if (this.keep) this.out = new Uint16Array(voxelsOf(h));
  }
  data(b: Uint8Array) {
    const n = voxelsOf(this.header!);
    const T = this.T;
    let i = 0;
    const room = n - this.pos;
    const pairs = Math.min(room, ((b.length - (this.carry >= 0 ? 1 : 0)) >> 1) + (this.carry >= 0 ? 1 : 0));
    if (pairs <= 0) {
      // a lone byte: the first half of the next voxel
      if (this.carry < 0 && b.length && this.pos < n) this.carry = b[0];
      return;
    }
    const dst = this.out ? this.out.subarray(this.pos, this.pos + pairs) : new Uint16Array(pairs);
    let k = 0;
    let lo = this.lo, hi = this.hi;
    if (this.carry >= 0) {
      const u = this.carry | (b[0] << 8);
      const v = u > 32767 ? u - 65536 : u;
      if (v < lo) lo = v; if (v > hi) hi = v;
      dst[k++] = T[u]; i = 1; this.carry = -1;
    }
    if (((b.byteOffset + i) & 1) === 0) {
      // aligned: read the int16s through a typed view
      const src = new Int16Array(b.buffer, b.byteOffset + i, pairs - k);
      for (let j = 0; j < src.length; j++) {
        const v = src[j];
        if (v < lo) lo = v; if (v > hi) hi = v;
        dst[k++] = T[v & 0xffff];
      }
      i += src.length * 2;
    } else {
      for (; k < pairs; k++, i += 2) {
        const u = b[i] | (b[i + 1] << 8);
        const v = u > 32767 ? u - 65536 : u;
        if (v < lo) lo = v; if (v > hi) hi = v;
        dst[k] = T[u];
      }
    }
    this.lo = lo; this.hi = hi;
    this.pos += pairs;
    if (i < b.length && this.pos < n) this.carry = b[i];
    if (this.emit) this.emit(this.out ? dst.slice() : dst);
  }
  info(): CtInfo {
    const h = this.header!;
    if (this.pos < voxelsOf(h)) throw new Error(`CT: short data (${this.pos} < ${voxelsOf(h)} voxels)`);
    return { dims: h.dims, ijkToRAS: h.ijkToRAS, range: [this.lo, this.hi] };
  }
}

/** uint16 code bytes -> the non-zero voxels' indices and codes (what SparseCodes holds). */
export class SparseSink implements NrrdSink {
  header: NrrdHeader | null = null;
  private idx = new Uint32Array(1 << 16);
  private code = new Uint16Array(1 << 16);
  private n = 0;
  private pos = 0;
  private carry = -1;
  begin(h: NrrdHeader) {
    if (h.type !== "uint16") throw new Error(`model codes are ${h.type}, expected uint16`);
    this.header = h;
  }
  private push(i: number, c: number) {
    if (this.n === this.idx.length) {
      const ni = new Uint32Array(this.idx.length * 2); ni.set(this.idx); this.idx = ni;
      const nc = new Uint16Array(this.code.length * 2); nc.set(this.code); this.code = nc;
    }
    this.idx[this.n] = i; this.code[this.n] = c; this.n++;
  }
  data(b: Uint8Array) {
    const total = voxelsOf(this.header!);
    let i = 0;
    if (this.carry >= 0 && b.length) {
      const c = this.carry | (b[0] << 8);
      if (c) this.push(this.pos, c);
      this.pos++; i = 1; this.carry = -1;
    }
    const pairs = Math.min(total - this.pos, (b.length - i) >> 1);
    if (pairs > 0) {
      if (((b.byteOffset + i) & 1) === 0) {
        const src = new Uint16Array(b.buffer, b.byteOffset + i, pairs);
        const base = this.pos;
        for (let j = 0; j < pairs; j++) { const c = src[j]; if (c !== 0) this.push(base + j, c); }
      } else {
        for (let j = 0; j < pairs; j++) { const c = b[i + 2 * j] | (b[i + 2 * j + 1] << 8); if (c !== 0) this.push(this.pos + j, c); }
      }
      this.pos += pairs; i += pairs * 2;
    }
    if (i < b.length && this.pos < total) this.carry = b[i];
  }
  result(): SparseCodes {
    const h = this.header!;
    if (this.pos < voxelsOf(h)) throw new Error(`model codes: short data (${this.pos} < ${voxelsOf(h)} voxels)`);
    return new SparseCodes(this.idx.slice(0, this.n), this.code.slice(0, this.n));
  }
}

// ── sparse serialization: "LNQS" v1 n 0 | idx (u32 x n) | code (u16 x n) ─────────────
export function encodeSparse(s: SparseCodes): Uint8Array<ArrayBuffer> {
  const n = s.idx.length;
  const out = new Uint8Array(16 + n * 6);
  const h = new DataView(out.buffer);
  out.set([0x4c, 0x4e, 0x51, 0x53]);            // "LNQS"
  h.setUint32(4, 1, true); h.setUint32(8, n, true);
  out.set(new Uint8Array(s.idx.buffer, s.idx.byteOffset, n * 4), 16);
  out.set(new Uint8Array(s.code.buffer, s.code.byteOffset, n * 2), 16 + n * 4);
  return out;
}
export function decodeSparse(buf: ArrayBuffer): SparseCodes {
  const h = new DataView(buf);
  if (h.getUint32(0, false) !== 0x4c4e5153 || h.getUint32(4, true) !== 1) throw new Error("not a prepared sparse model (LNQS v1)");
  const n = h.getUint32(8, true);
  return new SparseCodes(new Uint32Array(buf, 16, n), new Uint16Array(buf, 16 + n * 4, n));
}

// ── one item ─────────────────────────────────────────────────────────────────────

export class HttpError extends Error {
  constructor(readonly status: number, msg: string) { super(msg); }
}

export interface PrepOptions {
  cache: Cache | null;
  /** Hand the prepared data over (the case being opened) or only cache it (the next case). */
  needData: boolean;
  lowPriority?: boolean;
  onBytes?: (n: number) => void;
  /** Called with the prepared data as soon as it exists (before the cache write finishes). */
  onData?: (data: ArrayBuffer, info?: CtInfo) => void;
}

/** Is this item already prepared in the cache? (The CT needs both its data and its JSON.) */
export async function isPrepared(cache: Cache, item: PrepItem): Promise<boolean> {
  if (!(await cache.match(item.key))) return false;
  return item.kind !== "ct" || !!(await cache.match(`${item.key}.json`));
}

/** Prepare one item: from the cache if it is there, else download + convert (+ cache). */
export async function prepareItem(item: PrepItem, o: PrepOptions): Promise<{ cached: boolean }> {
  if (o.cache && await isPrepared(o.cache, item)) {
    if (o.needData) {
      const data = await (await o.cache.match(item.key))!.arrayBuffer();
      const info = item.kind === "ct" ? await (await o.cache.match(`${item.key}.json`))!.json() as CtInfo : undefined;
      o.onData?.(data, info);
    }
    return { cached: true };
  }
  const init = { credentials: "same-origin", priority: o.lowPriority ? "low" : "high" } as RequestInit;
  const res = await fetch(item.url, init);
  if (!res.ok || !res.body) throw new HttpError(res.status, `${item.label}: HTTP ${res.status}`);

  if (item.kind === "q") {
    const sink = new SparseSink();
    await readNrrd(res.body, item.label, sink, o.onBytes);
    const bytes = encodeSparse(sink.result());
    const put = o.cache?.put(item.key, new Response(bytes)).catch(() => {});   // the Response copies the bytes
    if (o.needData) o.onData?.(bytes.buffer as ArrayBuffer);
    await put;
    return { cached: false };
  }

  // CT: half floats, streamed into the cache as they are made, and kept whole when the page needs them
  if (!o.cache && !o.needData) return { cached: false };
  const sc: { ctl?: ReadableStreamDefaultController<Uint8Array> } = {};
  let streaming = !!o.cache;
  const put = o.cache ? o.cache.put(item.key, new Response(new ReadableStream<Uint8Array>({ start(c) { sc.ctl = c; } }))) : null;
  put?.catch(() => { streaming = false; });                 // quota etc.: carry on without caching
  const sink = new HalfSink(o.cache ? (chunk) => {
    if (!streaming) return;
    try { sc.ctl!.enqueue(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength)); } catch { streaming = false; }
  } : undefined, o.needData);
  let info: CtInfo;
  try {
    if (item.slabs) {
      // slabs straight through, in z order: the same chunks the NRRD would have given
      const sl = item.slabs, sv = sl.dims[0] * sl.dims[1];
      const out = o.needData ? new Uint16Array(sv * sl.dims[2]) : null;
      let lo = 32767, hi = -32768;
      await readSlabsInOrder(res.body, sl, o.onBytes, (z0, _z1, half, r) => {
        lo = Math.min(lo, r[0]); hi = Math.max(hi, r[1]);
        if (out) out.set(half, z0 * sv);
        if (streaming) {
          try { sc.ctl!.enqueue(new Uint8Array(half.buffer, half.byteOffset, half.byteLength)); } catch { streaming = false; }
        }
      });
      sink.out = out;
      info = { dims: sl.dims, ijkToRAS: item.ijkToRAS ?? [], range: [lo, hi] };
    } else {
      await readNrrd(res.body, item.label, sink, o.onBytes);
      info = sink.info();
    }
  } catch (e) {
    try { sc.ctl?.error(e); } catch { /* the cache gave up already */ }
    await put?.catch(() => {});
    await o.cache?.delete(item.key).catch(() => false);
    throw e;
  }
  try { sc.ctl?.close(); } catch { /* the cache gave up already */ }
  if (o.needData) o.onData?.(sink.out!.buffer as ArrayBuffer, info);   // the cache write carries on meanwhile
  if (put) {
    const ok = await put.then(() => true, () => false);
    if (ok && streaming) await o.cache!.put(`${item.key}.json`, Response.json(info)).catch(() => {});
    else await o.cache!.delete(item.key).catch(() => false);
  }
  return { cached: false };
}

// ── LNQ CT slabs ─────────────────────────────────────────────────────────────────

/** The whole slab file as one stream: decode each member as soon as its bytes are in, in z order. */
async function readSlabsInOrder(body: ReadableStream<Uint8Array>, s: CtSlabs, onBytes: ((n: number) => void) | undefined,
  each: (z0: number, z1: number, half: Uint16Array, range: [number, number]) => void): Promise<void> {
  const reader = body.getReader(), K = slabCount(s), [nx, ny] = s.dims;
  let k = 0, buf = new Uint8Array(s.offsets[1] - s.offsets[0]), have = 0;
  while (k < K) {
    const { value, done } = await reader.read();
    if (done) break;
    onBytes?.(value.length);
    let off = 0;
    while (off < value.length && k < K) {
      const take = Math.min(buf.length - have, value.length - off);
      buf.set(value.subarray(off, off + take), have);
      have += take; off += take;
      if (have < buf.length) break;
      const [z0, z1] = slabZ(s, k);
      const half = new Uint16Array((z1 - z0) * nx * ny);
      each(z0, z1, half, decodeSlab(await inflate(buf), nx, ny, z1 - z0, half));
      if (++k < K) { buf = new Uint8Array(s.offsets[k + 1] - s.offsets[k]); have = 0; }
    }
  }
  if (k < K) throw new Error(`CT: the download ended after ${k} of ${K} slabs`);
}

/** The server answered a range request with the whole file: fetch the CT another way. */
export class NoRangeError extends Error {}

/** Fetch and decode these slabs of the CT, one at a time in this order, each by an HTTP range
 *  request (the case being opened: the page shows each slab as it arrives). */
export async function fetchCtSlabs(item: PrepItem, which: number[], lowPriority: boolean,
  onSlab: (k: number, z0: number, z1: number, half: Uint16Array, range: [number, number]) => void,
  onBytes?: (n: number) => void): Promise<void> {
  const s = item.slabs;
  if (!s) throw new Error("fetchCtSlabs: not a slab CT");
  const [nx, ny] = s.dims;
  for (const k of which) {
    const a = s.offsets[k], b = s.offsets[k + 1];
    const res = await fetch(item.url, { credentials: "same-origin", priority: lowPriority ? "low" : "high",
      headers: { Range: `bytes=${a}-${b - 1}` } } as RequestInit);
    if (!res.ok) throw new HttpError(res.status, `CT slab ${k}: HTTP ${res.status}`);
    if (res.status !== 206) { await res.body?.cancel(); throw new NoRangeError(`CT slab ${k}: the server sent the whole file (HTTP ${res.status})`); }
    const member = new Uint8Array(await res.arrayBuffer());
    if (member.length !== b - a) throw new Error(`CT slab ${k}: ${member.length} bytes, expected ${b - a}`);
    onBytes?.(member.length);
    const [z0, z1] = slabZ(s, k);
    const half = new Uint16Array((z1 - z0) * nx * ny);
    const r = decodeSlab(await inflate(member), nx, ny, z1 - z0, half);
    onSlab(k, z0, z1, half, r);
  }
}
