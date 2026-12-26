/**
 * LNQ CT slabs, parity with the source: for each case, decode every slab of ct-slabs.bin (written
 * by web/worker/ct_slabs.py) with annotate/ctslab.ts and compare with the half floats the app
 * makes from the gzip NRRD (annotate/prep.ts HalfSink): every voxel, and the HU range.
 *
 *   deno run -A --no-check web/test/ctslab-parity.ts [MED_LYMPH_001 ...]   (default: every case with slabs)
 */
import { type CtSlabs, decodeSlab, inflate, slabCount, slabZ } from "../annotate/ctslab.ts";
import { HalfSink } from "../annotate/prep.ts";
import { readNrrd } from "../annotate/nrrd-typed.ts";

const home = Deno.env.get("HOME")!;
const PAY = `${home}/lnq-data/web-payloads/ct_lymph_nodes/v1`, DATA = `${home}/lnq-data/idc/ct_lymph_nodes/nrrd`;
let cases = Deno.args;
if (!cases.length) {
  cases = [];
  for await (const e of Deno.readDir(PAY)) {
    if (!e.isDirectory) continue;
    try { if (JSON.parse(await Deno.readTextFile(`${PAY}/${e.name}/meta.json`)).ct?.slabs) cases.push(e.name); } catch { /* no meta */ }
  }
  cases.sort();
}
let fails = 0;
for (const c of cases) {
  const t0 = performance.now();
  const s = JSON.parse(await Deno.readTextFile(`${PAY}/${c}/meta.json`)).ct.slabs as CtSlabs;
  const sink = new HalfSink();
  await readNrrd((await Deno.open(`${DATA}/${c}_0000.nrrd`)).readable, c, sink);
  const want = sink.out!, info = sink.info();
  const file = await Deno.readFile(`${PAY}/${c}/${s.file}`);
  const [nx, ny] = s.dims, sv = nx * ny;
  const got = new Uint16Array(want.length);
  let lo = 32767, hi = -32768;
  const t1 = performance.now();
  let tDecode = 0;
  for (let k = 0; k < slabCount(s); k++) {
    const [z0, z1] = slabZ(s, k);
    const bytes = await inflate(file.subarray(s.offsets[k], s.offsets[k + 1]));
    const td = performance.now();
    const [a, b] = decodeSlab(bytes, nx, ny, z1 - z0, got.subarray(z0 * sv, z1 * sv));
    tDecode += performance.now() - td;
    lo = Math.min(lo, a); hi = Math.max(hi, b);
  }
  let diff = 0;
  for (let i = 0; i < want.length; i++) if (got[i] !== want[i]) diff++;
  const ok = diff === 0 && s.dims.join() === info.dims.join() && lo === info.range[0] && hi === info.range[1] &&
    s.range[0] === lo && s.range[1] === hi && file.length === s.size;
  console.log(`${ok ? "ok  " : "FAIL"} ${c}: ${diff} voxels differ, range ${lo}..${hi} (NRRD ${info.range.join("..")}, meta ${s.range.join("..")}), ` +
    `${slabCount(s)} slabs, decode ${Math.round(performance.now() - t1)} ms (MED ${Math.round(tDecode)} ms), total ${Math.round(performance.now() - t0)} ms`);
  if (!ok) fails++;
}
console.log(fails ? `${fails} FAILED` : `all ${cases.length} identical`);
Deno.exit(fails ? 1 : 0);
