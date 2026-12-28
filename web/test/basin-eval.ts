/**
 * Basins (annotate/basins.ts buildBasins / findingsAt) against the plain connected components (clustersAt) on
 * real payloads: findings per threshold, whether the count only grows as the threshold falls, how
 * many components at p = 0.5 the basins split, and the build time.
 *
 *   deno run -A --no-check web/test/basin-eval.ts [--root DIR] [--h 0,0.5,1] [--dump FILE] CASE...
 *
 * --dump writes, for the first --cfg, every split component at p = 0.5 (case, model, its groups' voxel
 * lists and seam voxels) as JSON for web/test/basin-shots.py to draw. Nothing leaves this machine.
 */
import { fetchTypedNrrd } from "../annotate/nrrd-typed.ts";
import { SparseCodes } from "../annotate/residual.ts";
import { CaseState, type Meta } from "../annotate/case-state.ts";
import { buildBasins, findingsAt } from "../annotate/basins.ts";
import { codeOf, fmtP } from "../annotate/quant.ts";

const args = [...Deno.args];
const opt = (k: string, d: string) => { const i = args.indexOf(k); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v; };
const root = opt("--root", `${Deno.env.get("HOME")}/lnq-data/web-payloads/ct_lymph_nodes/v1`);
const CFG = opt("--cfg", "0:1,0.5:1,1:1").split(",").map((x) => x.split(":").map(Number) as [number, number]);
const dump = opt("--dump", "");
const cases = args.length ? args : ["MED_LYMPH_001", "MED_LYMPH_025", "MED_LYMPH_047", "MED_LYMPH_087"];
const FLOOR_ML = 0.065;
const SHOW = [0.9, 0.5, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 3e-7, 1e-7];
const dumped: unknown[] = [];

for (const c of cases) {
  const meta = JSON.parse(await Deno.readTextFile(`${root}/${c}/meta.json`)) as Meta;
  const lo = (meta.quant as { storage_floor: number }).storage_floor;
  const sweep: number[] = [];
  for (let e = Math.log10(0.99); e >= Math.log10(lo) - 1e-9; e -= (Math.log10(0.99) - Math.log10(lo)) / 60) sweep.push(10 ** e);
  const models = [...meta.models].sort((a, b) => a.bit - b.bit);
  const sparse = [];
  for (const m of models) sparse.push(SparseCodes.fromDense((await fetchTypedNrrd(`file://${root}/${c}/${m.file}`)).data as Uint16Array));
  const n = meta.grid.dims[0] * meta.grid.dims[1] * meta.grid.dims[2];
  const st = new CaseState(meta, new Uint8Array(n), sparse);
  const minVox = Math.max(1, Math.ceil(FLOOR_ML / st.voxelMl - 1e-9));
  console.log(`\n${c}  dims ${meta.grid.dims.join("x")}  floor ${minVox} vox  storage floor ${lo}`);
  for (let m = 0; m < models.length; m++) {
    const name = models[m].anatomy.padEnd(15);
    const cc = (p: number) => st.clustersAt(m, codeOf(p), minVox).list.length;
    const showP = SHOW.filter((p) => p >= lo * 0.999);
    console.log(`  ${name} ${sparse[m].n} entries`);
    console.log(`    ${"".padEnd(14)} ${showP.map((p) => fmtP(p).padStart(6)).join(" ")}   drops(CC sweep)`);
    let ccDrops = 0, prev = -1;
    for (const p of sweep) { const k = cc(p); if (prev >= 0 && k < prev) ccDrops++; prev = k; }
    console.log(`    ${"components".padEnd(14)} ${showP.map((p) => String(cc(p)).padStart(6)).join(" ")}   ${ccDrops}`);
    for (const [h, sig] of CFG) {
      const B = buildBasins(sparse[m], st.dims, minVox, h, minVox * sig);
      const fa = (p: number) => findingsAt(B, sparse[m], st.seg, st.dims, codeOf(p), minVox);
      let drops = 0, maxDrop = 0; prev = -1;
      let tList = 0;
      for (const p of sweep) {
        const t = performance.now();
        const k = fa(p).list.length;
        tList = Math.max(tList, performance.now() - t);
        if (prev >= 0 && k < prev) { drops++; maxDrop = Math.max(maxDrop, prev - k); }
        prev = k;
      }
      // components at 0.5 that the basins split into two or more listed findings
      const code = codeOf(0.5);
      const comps = st.clustersAt(m, code, minVox).list;
      const f = fa(0.5).list;
      const owner = new Map<number, number>();
      f.forEach((g, gi) => { for (const v of g.voxels) owner.set(v, gi); });
      let split = 0, pieces = 0;
      for (const comp of comps) {
        const gs = new Set<number>();
        for (const v of comp.voxels) { const g = owner.get(v); if (g !== undefined) gs.add(g); }
        if (gs.size > 1) {
          split++; pieces += gs.size;
          if (dump && h === CFG[0][0] && sig === CFG[0][1]) dumped.push({ case: c, model: models[m].anatomy, ml: +(comp.voxels.length * st.voxelMl).toFixed(3),
            groups: [...gs].map((gi) => ({ voxels: Array.from(f[gi].voxels), seam: Array.from(f[gi].seam), peak: f[gi].peakIdx,
              ml: +(f[gi].voxels.length * st.voxelMl).toFixed(3) })) });
        }
      }
      console.log(`    ${`h=${h} sig=${sig}`.padEnd(14)} ${showP.map((p) => String(fa(p).list.length).padStart(6)).join(" ")}   ${drops}${drops ? ` (max -${maxDrop})` : ""}` +
        `   build ${B.ms.toFixed(0)} ms, ${B.count} basins / ${B.roots} roots, list <= ${tList.toFixed(0)} ms;` +
        ` at 0.5: ${split} of ${comps.length} components split into ${pieces}`);
    }
  }
}
if (dump) { await Deno.writeTextFile(dump, JSON.stringify(dumped)); console.log(`\nwrote ${dumped.length} split components to ${dump}`); }
