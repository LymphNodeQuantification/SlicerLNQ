/**
 * Big-case check of the v2 per-model review on real payloads (MED_LYMPH_087 has a 4 L
 * abdominopelvic output): clustersAt timings per model and threshold, the biggest cluster against
 * a dense 26-connected BFS, the local re-threshold of that cluster, and accept + undo exactness.
 *
 *   deno run -A --no-check web/test/big-node-bench.ts MED_LYMPH_087
 */
import { fetchTypedNrrd } from "../annotate/nrrd-typed.ts";
import { SparseCodes } from "../annotate/residual.ts";
import { CaseState, DECIDED, type Meta } from "../annotate/case-state.ts";
import { ClusterEdit, Review } from "../annotate/review.ts";
import { codeOf } from "../annotate/quant.ts";

const root = `${Deno.env.get("HOME")}/lnq-data/web-payloads/ct_lymph_nodes/v1`;
const c = Deno.args[0] ?? "MED_LYMPH_087";
const meta = JSON.parse(await Deno.readTextFile(`${root}/${c}/meta.json`)) as Meta;
const models = [...meta.models].sort((a, b) => a.bit - b.bit);
const sparse = [];
for (const m of models) sparse.push(SparseCodes.fromDense((await fetchTypedNrrd(`file://${root}/${c}/${m.file}`)).data as Uint16Array));
const n = meta.grid.dims[0] * meta.grid.dims[1] * meta.grid.dims[2];
const st = new CaseState(meta, new Uint8Array(n), sparse);
const rv = new Review(st, "bench");
const T = <R>(label: string, f: () => R): R => { const t = performance.now(); const r = f(); console.log(`${label}: ${Math.round(performance.now() - t)} ms`); return r; };
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };

console.log(`${c}: ${meta.grid.dims.join("x")} · sparse entries ${sparse.map((s) => s.n).join(" / ")}`);
for (let m = 0; m < models.length; m++) {
  for (const p of [0.5, 0.1, 0.01, 1e-3, 1e-6]) {
    const r = T(`  ${models[m].anatomy} p>=${p}`, () => st.clustersAt(m, codeOf(p), rv.minVox()));
    const big = r.list[0];
    console.log(`    ${r.list.length} listed, ${r.hidden} below the floor, ${r.entries} voxels` +
      (big ? `; largest ${(big.voxels.length * st.voxelMl).toFixed(1)} mL` : ""));
  }
}

// the biggest cluster of any model at p 0.5
let bm = 0, best = rv.unset(0).list[0];
for (let m = 1; m < models.length; m++) { const x = rv.unset(m).list[0]; if (x && (!best || x.voxels.length > best.voxels.length)) { best = x; bm = m; } }
console.log(`biggest at p 0.5: ${models[bm].anatomy} ${(best.voxels.length * st.voxelMl).toFixed(0)} mL`);
// dense reference BFS on the codes
const sp = st.sparse[bm], cthr = rv.thr[bm];
const code = new Uint16Array(n);
for (let k = 0; k < sp.n; k++) code[sp.idx[k]] = sp.code[k];
const seen = new Uint8Array(n), q = [best.peakIdx];
seen[best.peakIdx] = 1;
const [dx, dy, dz] = st.dims;
T("dense BFS reference", () => {
  for (let h = 0; h < q.length; h++) {
    const i = q[h], z = Math.floor(i / st.sliceVox), r = i - z * st.sliceVox, y = Math.floor(r / dx), x = r - y * dx;
    for (let oz = -1; oz <= 1; oz++) for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
      const xx = x + ox, yy = y + oy, zz = z + oz;
      if (xx < 0 || yy < 0 || zz < 0 || xx >= dx || yy >= dy || zz >= dz) continue;
      const j = (zz * dy + yy) * dx + xx;
      if (!seen[j]) { seen[j] = 1; if (code[j] >= cthr) q.push(j); }
    }
  }
});
check(q.length === best.voxels.length, `biggest cluster ${best.voxels.length} = dense BFS ${q.length} (no ROI, no cap)`);

const ed = new ClusterEdit(st, best, null);
for (const p of [0.3, 0.1, 0.01]) {
  T(`local threshold p>=${p}`, () => ed.setThreshold(codeOf(p)));
  console.log(`  -> ${(st.pending!.count * st.voxelMl).toFixed(0)} mL`);
}
ed.undo(); ed.undo(); ed.undo();
const vox = T("extent", () => ed.voxels());
check(vox.length === best.voxels.length, "undoing the threshold moves restores the cluster");
ed.close();
const d = T("accept", () => rv.decide(best, vox, "accepted", models[bm].bit))!;
let inLabel = 0;
for (const i of best.voxels) if (st.seg[i] & (1 << models[bm].bit)) inLabel++;
check(!!d && inLabel === best.voxels.length, "accepted: every voxel in the label");
T("recompute after the decision", () => rv.unset(bm));
check(!rv.unset(bm).list.some((x) => x.key === best.key), "the decided cluster is no longer listed");
T("undo", () => st.undoLast());
let left = 0;
for (const i of best.voxels) if (st.seg[i] & DECIDED) left++;
check(left === 0 && rv.decided.length === 0, "undo restores it exactly");
console.log(fails ? `${fails} FAILED` : "all passed");
Deno.exit(fails ? 1 : 0);
