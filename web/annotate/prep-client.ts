/**
 * The page's side of case preparation (annotate/prep.ts, run in lnq-annotate-prep.js workers).
 *
 * openCase: the case being opened. Everything already prepared is read from the cache; every
 *   missing item gets its own worker, so the CT and the four models download and convert in
 *   parallel off the main thread. A CT stored as slabs (annotate/ctslab.ts) is not waited for:
 *   two workers fetch its slabs from the middle slice outwards, and the page shows each one as
 *   it arrives (PreparedCase.progressive); the whole CT goes into the cache once complete.
 * prefetchCase: the NEXT case, in the background: one worker, low-priority downloads, streamed
 *   into the cache (it only runs when there is room for it, and never holds a volume in memory).
 * pruneCache: keep the prepared data of the current and next case only (~400 MB each).
 */
import { reauthenticate } from "./auth.ts";
import { caseItems, caseOfKey, type CtInfo, decodeSparse, isPrepared, OLD_CACHES, PREP_CACHE, type PrepItem } from "./prep.ts";
import { type CtSlabs, slabCount, slabZ } from "./ctslab.ts";
import { int16ToHalfTable } from "./half.ts";
import type { SparseCodes } from "./residual.ts";

const WORKER_URL = "lnq-annotate-prep.js";
type Msg = { id: number; type: "bytes" | "data" | "slab" | "done" | "error"; n?: number; data?: ArrayBuffer; info?: CtInfo;
  cached?: boolean; message?: string; status?: number; noRange?: boolean; k?: number; z0?: number; z1?: number };

let seq = 0;
/** Run one item in its own worker. Resolves with the data (needData) once it is there; the worker
 *  is closed when it has also finished writing the cache. */
function runItem(item: PrepItem, needData: boolean, lowPriority: boolean, onBytes?: (n: number) => void):
  Promise<{ data?: ArrayBuffer; info?: CtInfo }> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL(WORKER_URL, location.href), { type: "module", name: `lnq-prep ${item.label}` });
    const id = ++seq;
    let got: { data?: ArrayBuffer; info?: CtInfo } | null = null;
    w.onmessage = (e: MessageEvent<Msg>) => {
      const m = e.data;
      if (m.id !== id) return;
      if (m.type === "bytes") onBytes?.(m.n ?? 0);
      else if (m.type === "data") { got = { data: m.data, info: m.info }; resolve(got); }
      else if (m.type === "done") { w.terminate(); if (!got) resolve({}); }
      else if (m.type === "error") {
        w.terminate();
        const err = new Error(m.message ?? "preparation failed") as Error & { status?: number };
        err.status = m.status;
        if (got) console.warn(`${item.label}: ${err.message} (after the data arrived)`); else reject(err);
      }
    };
    w.onerror = (e) => { w.terminate(); if (!got) reject(new Error(`${item.label}: worker failed: ${e.message}`)); };
    w.postMessage({ id, item, needData, lowPriority });
  });
}

/** runItem, re-authenticating (the "sign in again" prompt) when the session has expired. */
async function runItemAuthed(item: PrepItem, needData: boolean, lowPriority: boolean, onBytes?: (n: number) => void) {
  for (let tries = 0; ; tries++) {
    try { return await runItem(item, needData, lowPriority, onBytes); }
    catch (e) {
      if ((e as { status?: number }).status !== 401 || tries >= 2) throw e;
      await reauthenticate();
    }
  }
}

async function openCache(): Promise<Cache | null> {
  try {
    for (const old of OLD_CACHES) await caches.delete(old);
    return await caches.open(PREP_CACHE);
  } catch { return null; }
}

export interface PreparedCase {
  ctHalf: Uint16Array;
  ct: CtInfo;
  sparse: SparseCodes[];
  /** How many items came from the cache (0..5). */
  fromCache: number;
  /** Set when the CT is still arriving (slabs): ctHalf fills in as it does. */
  progressive?: ProgressiveCt;
}

/** A CT arriving slab by slab: ctHalf shows air (-1024 HU) where it has not arrived yet. */
export interface ProgressiveCt {
  slabs: CtSlabs;
  /** 1 for each slab that is in ctHalf. */
  loaded: Uint8Array;
  count: number;
  /** cb(z0, z1) for each slab already in (replayed now), then for each one as it arrives. */
  onSlab(cb: (z0: number, z1: number) => void): void;
  /** Resolves once the whole CT is in (and cached); rejects if it could not be fetched. */
  done: Promise<void>;
}

/** Run a slab CT worker: fetch these slabs in order; onSlab gets each decoded one. */
function runSlabWorker(item: PrepItem, which: number[], onSlab: (k: number, z0: number, z1: number, half: Uint16Array) => void,
  onBytes: (n: number) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL(WORKER_URL, location.href), { type: "module", name: "lnq-prep CT slabs" });
    const id = ++seq;
    w.onmessage = (e: MessageEvent<Msg>) => {
      const m = e.data;
      if (m.id !== id) return;
      if (m.type === "bytes") onBytes(m.n ?? 0);
      else if (m.type === "slab") onSlab(m.k!, m.z0!, m.z1!, new Uint16Array(m.data!));
      else if (m.type === "done") { w.terminate(); resolve(); }
      else if (m.type === "error") {
        w.terminate();
        reject(Object.assign(new Error(m.message ?? "CT slabs failed"), { status: m.status, noRange: m.noRange }));
      }
    };
    w.onerror = (e) => { w.terminate(); reject(new Error(`CT slabs: worker failed: ${e.message}`)); };
    w.postMessage({ id, item, needData: true, slabs: which });
  });
}

/** Start fetching a slab CT: two workers (two requests in flight), from the middle slab outwards
 *  (the axial view opens on the middle slice; the other views fill in around it). */
function startProgressive(item: PrepItem, cache: Cache | null, onBytes: (n: number) => void): { ctHalf: Uint16Array; ct: CtInfo; p: ProgressiveCt } {
  const s = item.slabs!, [nx, ny, nz] = s.dims, sv = nx * ny, K = slabCount(s);
  const ctHalf = new Uint16Array(sv * nz).fill(int16ToHalfTable()[-1024 & 0xffff]);
  const ct: CtInfo = { dims: s.dims, ijkToRAS: item.ijkToRAS ?? [], range: s.range };
  const subs: ((z0: number, z1: number) => void)[] = [];
  const loadOrder: number[] = [];
  const p: ProgressiveCt = {
    slabs: s, loaded: new Uint8Array(K), count: 0,
    onSlab(cb) { for (const k of loadOrder) cb(...slabZ(s, k)); subs.push(cb); },
    done: Promise.resolve(),
  };
  const got = (k: number, z0: number, z1: number, half: Uint16Array) => {
    if (p.loaded[k]) return;
    ctHalf.set(half, z0 * sv);
    p.loaded[k] = 1; p.count++; loadOrder.push(k);
    for (const cb of subs) cb(z0, z1);
  };
  const mid = Math.floor(K / 2), order = [mid];
  for (let d = 1; order.length < K; d++) { if (mid + d < K) order.push(mid + d); if (mid - d >= 0) order.push(mid - d); }
  const lanes = [order.filter((_, i) => i % 2 === 0), order.filter((_, i) => i % 2 === 1)].filter((l) => l.length);
  const lane = async (ks: number[]) => {
    for (let tries = 0; ; tries++) {
      const todo = ks.filter((k) => !p.loaded[k]);
      if (!todo.length) return;
      try { await runSlabWorker(item, todo, got, onBytes); return; }
      catch (e) {
        if ((e as { status?: number }).status !== 401 || tries >= 2) throw e;
        await reauthenticate();
      }
    }
  };
  p.done = Promise.all(lanes.map(lane)).catch(async (e) => {
    if (!(e as { noRange?: boolean }).noRange) throw e;
    // the server ignores range requests: the whole file in one go, then everything at once
    console.warn("CT slabs: no range requests here; downloading the CT whole");
    const r = await runItemAuthed({ ...item }, true, false);
    if (!r.data) throw new Error("the CT could not be prepared");
    ctHalf.set(new Uint16Array(r.data));
    for (let k = 0; k < K; k++) if (!p.loaded[k]) { p.loaded[k] = 1; p.count++; loadOrder.push(k); for (const cb of subs) cb(...slabZ(s, k)); }
  }).then(async () => {
    if (!cache || await isPrepared(cache, item).catch(() => true)) return;
    try {
      await cache.put(item.key, new Response(ctHalf));             // the Response copies the bytes
      await cache.put(`${item.key}.json`, Response.json(ct));
    } catch { await cache.delete(item.key).catch(() => false); }  // quota etc.: it just isn't cached
  });
  return { ctHalf, ct, p };
}

/** Open a case: the CT as half floats and each model's sparse codes, from the cache or freshly prepared. */
export async function openCase(caseId: string, payloadBase: string, meta: Parameters<typeof caseItems>[4],
  status: (msg: string) => void): Promise<PreparedCase> {
  const items = caseItems(location.origin, location.href, payloadBase, caseId, meta);
  const cache = await openCache();
  const prepared = await Promise.all(items.map((it) => cache ? isPrepared(cache, it) : Promise.resolve(false)));
  const total = items.reduce((s, it, k) => s + (prepared[k] ? 0 : it.size ?? 0), 0);
  const got = new Map<PrepItem, number>();
  let returned = false;                // after that, a still-arriving CT's progress is the page's to show
  const progress = () => {
    if (!total || returned) return;
    const n = [...got.values()].reduce((a, b) => a + b, 0);
    status(`downloading the case: ${Math.round(n / 1e6)} / ${Math.round(total / 1e6)} MB…`);
  };
  status(prepared.every(Boolean) ? "opening the prepared case…" : "downloading the case…");
  // a slab CT not prepared yet: started now, not waited for
  const ctItem = items[0];
  const prog = !prepared[0] && ctItem.slabs && typeof DecompressionStream !== "undefined"
    ? startProgressive(ctItem, cache, (n) => { got.set(ctItem, (got.get(ctItem) ?? 0) + n); progress(); }) : null;
  const results = await Promise.all(items.map(async (it, k) => {
    if (k === 0 && prog) return { data: undefined, info: undefined };
    if (prepared[k] && cache) {
      const data = await (await cache.match(it.key))!.arrayBuffer();
      const info = it.kind === "ct" ? await (await cache.match(`${it.key}.json`))!.json() as CtInfo : undefined;
      return { data, info };
    }
    return runItemAuthed(it, true, false, (n) => { got.set(it, n); progress(); });
  }));
  const [ct, ...models] = results;
  const sparse = models.map((r, k) => { if (!r.data) throw new Error(`${items[k + 1].label} could not be prepared`); return decodeSparse(r.data); });
  returned = true;
  if (prog) return { ctHalf: prog.ctHalf, ct: prog.ct, sparse, fromCache: prepared.filter(Boolean).length, progressive: prog.p };
  if (!ct.data || !ct.info) throw new Error("the CT could not be prepared");
  return { ctHalf: new Uint16Array(ct.data), ct: ct.info, sparse, fromCache: prepared.filter(Boolean).length };
}

export interface PrefetchState {
  caseId: string; done: boolean; skipped?: string; ms?: number; fromCache?: number; error?: string;
  /** Set once it has started: bytes to download (what is not cached yet), and how many are in. */
  total?: number; bytes?: number;
  /** Called as it goes (started, bytes, done). */
  onChange?: () => void;
}

/** Prepare the next case in the background (one worker, low priority, streamed to the cache). */
export async function prefetchCase(caseId: string, payloadBase: string, fetchMeta: () => Promise<Parameters<typeof caseItems>[4]>,
  state: PrefetchState): Promise<void> {
  const t0 = performance.now();
  try {
    const cache = await openCache();
    if (!cache) { state.skipped = "no Cache Storage"; return; }
    const est = await navigator.storage?.estimate?.().catch(() => null);
    if (est?.quota && est.usage != null && est.quota - est.usage < 1.2e9) { state.skipped = "not enough browser storage"; return; }
    const meta = await fetchMeta();
    const items = caseItems(location.origin, location.href, payloadBase, caseId, meta);
    const todo: PrepItem[] = [];
    for (const it of items) if (!(await isPrepared(cache, it))) todo.push(it);
    state.fromCache = items.length - todo.length;
    state.total = todo.reduce((s, it) => s + (it.size ?? 0), 0);
    state.bytes = 0;
    state.onChange?.();
    let before = 0, lastNote = 0;
    for (const it of todo) {
      await runItemAuthed(it, false, true, (n) => {
        state.bytes = before + n;
        const now = performance.now();
        if (now - lastNote > 500) { lastNote = now; state.onChange?.(); }
      });
      before += it.size ?? 0;
      state.bytes = before;
    }
  } catch (e) {
    state.error = (e as Error).message;
  } finally {
    state.done = true;
    state.ms = Math.round(performance.now() - t0);
    state.onChange?.();
  }
}

/** Drop prepared data of cases other than `keep` (the current and the next one). */
export async function pruneCache(keep: string[]) {
  try {
    const cache = await caches.open(PREP_CACHE);
    for (const req of await cache.keys()) {
      const c = caseOfKey(req.url);
      if (c && !keep.includes(c)) await cache.delete(req);
    }
  } catch { /* storage blocked */ }
}
