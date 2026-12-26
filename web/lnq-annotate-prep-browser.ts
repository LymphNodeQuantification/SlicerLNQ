/**
 * LNQ Annotate case-prep worker (bundled as lnq-annotate-prep.js): downloads one item of a case
 * (the CT, or one model's probability codes), converts it to what the viewer uses and caches it
 * (annotate/prep.ts). The page runs one of these per item for the case it is opening, and one,
 * at low priority, for the next case in the worklist.
 *
 *   in:  { id, item: PrepItem, needData, lowPriority }
 *        { id, item, slabs: [k, ...], lowPriority }     a slab CT: fetch just these slabs, in order,
 *                                                       by range requests (annotate/prep.ts fetchCtSlabs)
 *   out: { id, type: "bytes", n }                       download progress (throttled)
 *        { id, type: "slab", k, z0, z1, data, range }   one decoded slab, as half floats (transferred)
 *        { id, type: "data", data, info? }              the prepared data (transferred)
 *        { id, type: "done", cached }                   finished, including the cache write
 *        { id, type: "error", message, status?, noRange? }  status 401 = the sign-in expired;
 *                                                       noRange: the server ignores range requests
 */
import { fetchCtSlabs, HttpError, NoRangeError, PREP_CACHE, type PrepItem, prepareItem } from "./annotate/prep.ts";

const post = (m: Record<string, unknown>, transfer: Transferable[] = []) =>
  (self as unknown as { postMessage(m: unknown, t: Transferable[]): void }).postMessage(m, transfer);

self.onmessage = async (e: MessageEvent) => {
  const { id, item, needData, lowPriority, slabs } = e.data as { id: number; item: PrepItem; needData: boolean; lowPriority?: boolean; slabs?: number[] };
  if (slabs) {
    try {
      await fetchCtSlabs(item, slabs, !!lowPriority, (k, z0, z1, half, range) => post({ id, type: "slab", k, z0, z1, data: half.buffer, range }, [half.buffer as ArrayBuffer]),
        (n) => post({ id, type: "bytes", n }));
      post({ id, type: "done" });
    } catch (err) {
      post({ id, type: "error", message: (err as Error).message ?? String(err), status: err instanceof HttpError ? err.status : undefined,
        noRange: err instanceof NoRangeError });
    }
    return;
  }
  let cache: Cache | null = null;
  try { cache = await caches.open(PREP_CACHE); } catch { /* storage blocked: prepare in memory only */ }
  let bytes = 0, last = 0;
  try {
    const r = await prepareItem(item, {
      cache, needData, lowPriority,
      onBytes: (n) => {
        bytes += n;
        const now = Date.now();
        if (now - last > 150) { last = now; post({ id, type: "bytes", n: bytes }); }
      },
      onData: (data, info) => post({ id, type: "data", data, info }, [data]),
    });
    post({ id, type: "done", cached: r.cached });
  } catch (err) {
    post({ id, type: "error", message: (err as Error).message ?? String(err), status: err instanceof HttpError ? err.status : undefined });
  }
};
