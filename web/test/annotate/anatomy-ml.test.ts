/** CaseState.anatomyMl's word-skipping fast path == a plain per-voxel count. */
import { assertEquals } from "jsr:@std/assert@1";
import { ANAT_MASK, CaseState } from "../../annotate/case-state.ts";

Deno.test("anatomyMl fast path == per-voxel count", () => {
  for (const [n, off] of [[1_000_003, 0], [4096, 0], [17, 0], [1003, 1]]) {
    const buf = new Uint8Array(n + off);
    const seg = buf.subarray(off);                                   // off = 1: unaligned, slow path
    let s = 12345;
    for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) >>> 0; if ((s >>> 16) % 7 === 0) seg[i] = (s >>> 8) & 0xff; }
    const want = [0, 0, 0, 0];
    for (let i = 0; i < n; i++) { const v = seg[i] & ANAT_MASK; for (let b = 0; b < 4; b++) if (v & (1 << b)) want[b]++; }
    const got = CaseState.prototype.anatomyMl.call({ seg, n, voxelMl: 1 } as unknown as CaseState);
    assertEquals(got, want, `n=${n} off=${off}`);
  }
});
