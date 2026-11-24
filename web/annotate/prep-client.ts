/**
 * The page's side of case preparation (annotate/prep.ts, run in lnq-annotate-prep.js workers).
 *
 * openCase: the case being opened. Everything already prepared is read from the cache; every
 *   missing item gets its own worker, so the CT and the four models download and convert in
 *   parallel off the main thread.
 * prefetchCase: the NEXT case, in the background: one worker, low-priority downloads, streamed
 *   into the cache (it only runs when there is room for it, and never holds a volume in memory).
 * pruneCache: keep the prepared data of the current and next case only (~400 MB each).
 */
import { reauthenticate } from "./auth.ts";
import { caseItems, caseOfKey, type CtInfo, decodeSparse, isPrepared, OLD_CACHES, PREP_CACHE, type PrepItem } from "./prep.ts";
import type { SparseCodes } from "./residual.ts";

const WORKER_URL = "lnq-annotate-prep.js";
type Msg = { id: number; type: "bytes" | "data" | "done" | "error"; n?: number; data?: ArrayBuffer; info?: CtInfo;
  cached?: boolean; message?: string; status?: number };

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
}

/** Open a case: the CT as half floats and each model's sparse codes, from the cache or freshly prepared. */
export async function openCase(caseId: string, payloadBase: string, meta: Parameters<typeof caseItems>[4],
  status: (msg: string) => void): Promise<PreparedCase> {
  const items = caseItems(location.origin, location.href, payloadBase, caseId, meta);
  const cache = await openCache();
  const prepared = await Promise.all(items.map((it) => cache ? isPrepared(cache, it) : Promise.resolve(false)));
  const total = items.reduce((s, it, k) => s + (prepared[k] ? 0 : it.size ?? 0), 0);
  const got = new Map<PrepItem, number>();
  const progress = () => {
    if (!total) return;
    const n = [...got.values()].reduce((a, b) => a + b, 0);
    status(`downloading the case: ${Math.round(n / 1e6)} / ${Math.round(total / 1e6)} MB…`);
  };
  status(prepared.every(Boolean) ? "opening the prepared case…" : "downloading the case…");
  const results = await Promise.all(items.map(async (it, k) => {
    if (prepared[k] && cache) {
      const data = await (await cache.match(it.key))!.arrayBuffer();
      const info = it.kind === "ct" ? await (await cache.match(`${it.key}.json`))!.json() as CtInfo : undefined;
      return { data, info };
    }
    return runItemAuthed(it, true, false, (n) => { got.set(it, n); progress(); });
  }));
  const [ct, ...models] = results;
  if (!ct.data || !ct.info) throw new Error("the CT could not be prepared");
  return {
    ctHalf: new Uint16Array(ct.data), ct: ct.info,
    sparse: models.map((r, k) => { if (!r.data) throw new Error(`${items[k + 1].label} could not be prepared`); return decodeSparse(r.data); }),
    fromCache: prepared.filter(Boolean).length,
  };
}

export interface PrefetchState { caseId: string; done: boolean; skipped?: string; ms?: number; fromCache?: number; error?: string }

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
    let fromCache = 0;
    for (const it of items) {
      if (await isPrepared(cache, it)) { fromCache++; continue; }
      await runItemAuthed(it, false, true);
    }
    state.fromCache = fromCache;
  } catch (e) {
    state.error = (e as Error).message;
  } finally {
    state.done = true;
    state.ms = Math.round(performance.now() - t0);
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
