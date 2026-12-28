/**
 * LNQ Annotate basin worker (bundled as lnq-annotate-basins.js): builds one model's basins
 * (annotate/basins.ts) off the page's thread, so opening a case never waits on it.
 *
 *   in:  { id, idx: Uint32Array, code: Uint16Array, dims, floorVox, h }
 *   out: { id, basins }      (its arrays transferred)
 *        { id, error }
 */
import { basinBuffers, buildBasins } from "./annotate/basins.ts";
import { SparseCodes } from "./annotate/residual.ts";
import type { Vec3i } from "./annotate/case-state.ts";

const post = (m: Record<string, unknown>, transfer: Transferable[] = []) =>
  (self as unknown as { postMessage(m: unknown, t: Transferable[]): void }).postMessage(m, transfer);

self.onmessage = (e: MessageEvent) => {
  const { id, idx, code, dims, floorVox, h } = e.data as { id: number; idx: Uint32Array; code: Uint16Array; dims: Vec3i; floorVox: number; h: number };
  try {
    const sp = new SparseCodes(idx, code);
    sp.indexRows(dims);
    const B = buildBasins(sp, dims, floorVox, h);
    post({ id, basins: B }, basinBuffers(B));
  } catch (err) {
    post({ id, error: (err as Error).message ?? String(err) });
  }
};
