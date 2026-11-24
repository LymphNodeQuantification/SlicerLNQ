/**
 * Case preparation: turn a case's downloads into exactly what the viewer needs, once, and keep
 * the result in the browser's Cache Storage, so opening it (above all "Save & next" into a case
 * prepared in the background) is a disk read instead of a download plus seconds of decoding.
 *
 *   CT          gzip NRRD int16 (~190 MB) -> raw half floats (r16float texture data, ~360 MB)
 *               + a small JSON (dims, ijkToRAS, HU range)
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
}

interface MetaLike {
  ct: { url: string; size: number };
  models: { bit: number; model: string; anatomy: string; file: string; size?: number; sha256?: string }[];
}

/** The prepared items of one case, CT first, then the models in bit order. */
export function caseItems(origin: string, appBase: string, payloadBase: string, caseId: string, meta: MetaLike): PrepItem[] {
  const root = `${origin}${PREFIX}${encodeURIComponent(caseId)}/`;
  const ctUrl = new URL(meta.ct.url.replace(/^\//, ""), appBase).href;
  const items: PrepItem[] = [{ kind: "ct", url: ctUrl, key: `${root}ct-${meta.ct.size}.f16`, label: "CT", size: meta.ct.size }];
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
    await readNrrd(res.body, item.label, sink, o.onBytes);
    info = sink.info();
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
