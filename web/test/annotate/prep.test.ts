/**
 * Case preparation (annotate/prep.ts) against the plain decode, on a real case from the local
 * mirror (skipped when it is not there):
 *   - model codes: SparseSink == SparseCodes.fromDense(dense decode), and the LNQS round trip;
 *   - CT: HalfSink == the int16 -> half table over the dense decode, and the HU range;
 *   - odd chunk boundaries (every split of a uint16 across chunks).
 *
 *   deno test -A web/test/annotate/prep.test.ts
 */
import { assert, assertEquals } from "jsr:@std/assert@1";
import { DenseSink, readNrrd } from "../../annotate/nrrd-typed.ts";
import { decodeSparse, encodeSparse, HalfSink, SparseSink } from "../../annotate/prep.ts";
import { int16ToHalfTable } from "../../annotate/half.ts";
import { SparseCodes } from "../../annotate/residual.ts";

const HOME = Deno.env.get("HOME");
const CASE = "MED_LYMPH_061";
const PAY = `${HOME}/lnq-data/web-payloads/ct_lymph_nodes/v1/${CASE}`;
const CT = `${HOME}/lnq-data/idc/ct_lymph_nodes/nrrd/${CASE}_0000.nrrd`;
const have = (p: string) => { try { return Deno.statSync(p).isFile; } catch { return false; } };
const stream = async (p: string) => (await Deno.open(p)).readable;

/** Re-chunk a stream into pieces of the given sizes (cycled), to hit every alignment. */
function rechunk(src: ReadableStream<Uint8Array>, sizes: number[]): ReadableStream<Uint8Array<ArrayBuffer>> {
  let k = 0, buf = new Uint8Array(0);
  const reader = src.getReader();
  return new ReadableStream({
    async pull(c) {
      const want = sizes[k++ % sizes.length];
      while (buf.length < want) {
        const { value, done } = await reader.read();
        if (done) break;
        const m = new Uint8Array(buf.length + value.length); m.set(buf); m.set(value, buf.length); buf = m;
      }
      if (!buf.length) { c.close(); return; }
      // copy into a fresh buffer at an odd offset half the time, so typed views can't be used blindly
      const n = Math.min(want, buf.length), odd = k % 2;
      const out = new Uint8Array(new ArrayBuffer(n + odd), odd, n);
      out.set(buf.subarray(0, n));
      buf = buf.slice(n);
      c.enqueue(out);
    },
  });
}

for (const model of ["axillary", "abdominopelvic"]) {
  Deno.test({ name: `sparse ${model} codes == fromDense`, ignore: !have(`${PAY}/q-${model}-v1.nrrd`), fn: async () => {
    const dense = new DenseSink();
    await readNrrd((await stream(`${PAY}/q-${model}-v1.nrrd`)) as ReadableStream<Uint8Array<ArrayBuffer>>, model, dense);
    const want = SparseCodes.fromDense(dense.result(model).data as Uint16Array);
    for (const sizes of [[65536], [1, 2, 3, 4093, 65537]]) {
      const sink = new SparseSink();
      await readNrrd(sizes.length === 1 ? (await stream(`${PAY}/q-${model}-v1.nrrd`)) as ReadableStream<Uint8Array<ArrayBuffer>>
        : rechunk(await stream(`${PAY}/q-${model}-v1.nrrd`), sizes), model, sink);
      const got = sink.result();
      assertEquals(got.n, want.n, "voxel count");
      assertEquals(got.idx, want.idx);
      assertEquals(got.code, want.code);
    }
    const rt = decodeSparse(encodeSparse(want).buffer);
    assertEquals(rt.idx, want.idx);
    assertEquals(rt.code, want.code);
    assert(want.n > 0);
  } });
}

Deno.test({ name: "CT half floats == int16 table over the dense decode", ignore: !have(CT), fn: async () => {
  const dense = new DenseSink();
  await readNrrd((await stream(CT)) as ReadableStream<Uint8Array<ArrayBuffer>>, "CT", dense);
  const ct = dense.result("CT").data as Int16Array;
  const T = int16ToHalfTable();
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < ct.length; i++) { const v = ct[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
  // whole array (aligned chunks)
  const sink = new HalfSink();
  await readNrrd((await stream(CT)) as ReadableStream<Uint8Array<ArrayBuffer>>, "CT", sink);
  const out = sink.out!;
  let bad = -1;
  for (let i = 0; i < ct.length; i++) if (out[i] !== T[ct[i] & 0xffff]) { bad = i; break; }
  assertEquals(bad, -1, `first mismatch at voxel ${bad}`);
  assertEquals(sink.info().range, [lo, hi]);
  // streamed chunks at odd boundaries, reassembled
  const parts: Uint16Array[] = [];
  const s2 = new HalfSink((c) => parts.push(c));
  await readNrrd(rechunk(await stream(CT), [7, 65536, 1, 131071]), "CT", s2);
  let k = 0;
  for (const p of parts) for (let j = 0; j < p.length; j++, k++) if (p[j] !== out[k]) { bad = k; break; }
  assertEquals(bad, -1, `streamed mismatch at voxel ${bad}`);
  assertEquals(k, ct.length);
  assertEquals(s2.info().range, [lo, hi]);
} });

Deno.test("HalfSink and SparseSink: every chunk split (incl. lone bytes and odd offsets)", () => {
  const n = 50003;
  const vals = new Int16Array(n);
  for (let i = 0; i < n; i++) vals[i] = i % 5 === 0 ? 0 : ((i * 7919) % 6000) - 3000;
  const bytes = new Uint8Array(vals.buffer);
  const T = int16ToHalfTable();
  const want = SparseCodes.fromDense(new Uint16Array(vals.buffer));
  const hdr = (type: "int16" | "uint16") => ({ type, dims: [n, 1, 1] as [number, number, number], ijkToRAS: [], fields: {} });
  for (const sizes of [[64], [7, 64, 1, 33], [1], [3, 1, 1, 2]]) {
    const parts: Uint16Array[] = [];
    const half = new HalfSink((c) => parts.push(c), true), sparse = new SparseSink();
    half.begin(hdr("int16")); sparse.begin(hdr("uint16"));
    for (let off = 0, k = 0; off < bytes.length; k++) {
      const len = Math.min(sizes[k % sizes.length], bytes.length - off), odd = k % 2;
      const chunk = new Uint8Array(new ArrayBuffer(len + odd), odd, len);
      chunk.set(bytes.subarray(off, off + len));
      half.data(chunk); sparse.data(chunk); off += len;
    }
    for (let i = 0; i < n; i++) if (half.out![i] !== T[vals[i] & 0xffff]) throw new Error(`half: voxel ${i} with chunks ${sizes}`);
    let p = 0;
    for (const c of parts) for (let j = 0; j < c.length; j++, p++) if (c[j] !== half.out![p]) throw new Error(`emitted: voxel ${p}`);
    assertEquals(p, n);
    const got = sparse.result();
    assertEquals(got.idx, want.idx);
    assertEquals(got.code, want.code);
  }
});
