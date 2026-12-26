// LNQ CT slabs (annotate/ctslab.ts): the decoder inverts the encoder exactly, including values
// that wrap int16 arithmetic, and through a real gzip member.
import { assertEquals } from "jsr:@std/assert@1";
import { decodeSlab, encodeSlabPlanes, inflate } from "../../annotate/ctslab.ts";
import { halfToFloat, int16ToHalfTable } from "../../annotate/half.ts";

const T = int16ToHalfTable();

function roundTrip(v: Int16Array, nx: number, ny: number, nz: number) {
  const planes = encodeSlabPlanes(v, nx, ny, nz);
  const out = new Uint16Array(v.length);
  const range = decodeSlab(planes, nx, ny, nz, out);
  for (let i = 0; i < v.length; i++) if (out[i] !== T[v[i] & 0xffff]) throw new Error(`voxel ${i}: ${halfToFloat(out[i])} != ${v[i]}`);
  let lo = 32767, hi = -32768;
  for (const x of v) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  assertEquals(range, [lo, hi]);
  return planes;
}

Deno.test("ctslab: a CT-like slab round-trips", () => {
  const nx = 37, ny = 23, nz = 5, v = new Int16Array(nx * ny * nz);
  let s = 12345;
  const rnd = () => (s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const inside = (x - 18) ** 2 + (y - 11) ** 2 < 100;
    v[(z * ny + y) * nx + x] = inside ? Math.round(40 + 30 * rnd() + z * 3) : -1024;
  }
  roundTrip(v, nx, ny, nz);
});

Deno.test("ctslab: extreme values wrap and still round-trip", () => {
  const nx = 6, ny = 4, nz = 3, v = new Int16Array(nx * ny * nz);
  const vals = [-32768, 32767, 0, -1, 1, -3024, 3071, 32767, -32768];
  for (let i = 0; i < v.length; i++) v[i] = vals[(i * 7) % vals.length];
  roundTrip(v, nx, ny, nz);
});

Deno.test("ctslab: one slice, one row, one voxel", () => {
  roundTrip(Int16Array.from([5, -7, 300]), 3, 1, 1);
  roundTrip(Int16Array.from([-1024]), 1, 1, 1);
  roundTrip(Int16Array.from([1, 2, 3, 4, 5, 6]), 1, 2, 3);
});

Deno.test("ctslab: through gzip (the browser's DecompressionStream)", async () => {
  const nx = 16, ny = 16, nz = 4, v = new Int16Array(nx * ny * nz).map((_, i) => (i % 97) - 50);
  const planes = encodeSlabPlanes(v, nx, ny, nz);
  const gz = new Uint8Array(await new Response(new Blob([planes]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer());
  const back = await inflate(gz);
  assertEquals(back, planes);
  const out = new Uint16Array(v.length);
  decodeSlab(back, nx, ny, nz, out);
  assertEquals(Array.from(out), Array.from(v, (x) => T[x & 0xffff]));
});
