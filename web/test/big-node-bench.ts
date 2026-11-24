/**
 * Big-node check on real payloads (MED_LYMPH_087's 4 L abdominopelvic output): whole-component
 * selection, uncapped re-threshold, the keep decision and large-component labelling — timings plus
 * a cross-check of the run-based flood against a plain dense BFS.
 *
 *   deno run -A --no-check web/test/big-node-bench.ts MED_LYMPH_087
 */
import { fetchTypedNrrd } from "../annotate/nrrd-typed.ts";
import { SparseCodes } from "../annotate/residual.ts";
import { CaseState, type Meta } from "../annotate/case-state.ts";
import { codeOf } from "../annotate/quant.ts";

const root = `${Deno.env.get("HOME")}/lnq-data/web-payloads/ct_lymph_nodes/v1`;
const c = Deno.args[0] ?? "MED_LYMPH_087";
const meta = JSON.parse(await Deno.readTextFile(`${root}/${c}/meta.json`)) as Meta;
const seg0 = await fetchTypedNrrd(`file://${root}/${c}/seg0.nrrd`);
const models = [...meta.models].sort((a, b) => a.bit - b.bit);
const sparse = [];
for (const m of models) sparse.push(SparseCodes.fromDense((await fetchTypedNrrd(`file://${root}/${c}/${m.file}`)).data as Uint16Array));
const st = new CaseState(meta, seg0.data as Uint8Array, sparse);
const T = (label: string, f: () => unknown) => { const t = performance.now(); const r = f(); console.log(`${label}: ${Math.round(performance.now() - t)} ms`); return r; };
let fails = 0;
const check = (ok: boolean, msg: string) => { console.log(`${ok ? "PASS" : "FAIL"} ${msg}`); if (!ok) fails++; };

// dense reference BFS (26-conn) for one anatomy component
const denseComp = (bit: number, i0: number) => {
  const mask = 1 << bit, seen = new Uint8Array(st.n), out: number[] = [i0];
  seen[i0] = 1;
  const [dx, dy, dz] = st.dims;
  for (let h = 0; h < out.length; h++) {
    const i = out[h], z = Math.floor(i / st.sliceVox), r = i - z * st.sliceVox, y = Math.floor(r / dx), x = r - y * dx;
    for (let oz = -1; oz <= 1; oz++) for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
      const xx = x + ox, yy = y + oy, zz = z + oz;
      if (xx < 0 || yy < 0 || zz < 0 || xx >= dx || yy >= dy || zz >= dz) continue;
      const j = (zz * dy + yy) * dx + xx;
      if (!seen[j] && (st.seg[j] & mask)) { seen[j] = 1; out.push(j); }
    }
  }
  return out.length;
};

const large = T("largeComponents(50 mL)", () => st.largeComponents(50)) as ReturnType<typeof st.largeComponents>;
for (const l of large) console.log(`  ${models[l.bit].anatomy} ${l.ml.toFixed(1)} mL  rep ${l.rep}  bbox ${l.lo}..${l.hi}`);
const big = large[0];
const i0 = st.index(...big.rep);
const comp = T("component (run flood)", () => st.component(big.bit, i0)) as Int32Array;
const ref = T("component (dense BFS reference)", () => denseComp(big.bit, i0)) as number;
check(comp.length === ref && comp.length === big.voxels, `whole component ${comp.length} = dense BFS ${ref} = labelling ${big.voxels} (no cap)`);
check(new Set(comp).size === comp.length, "no duplicate voxels");

T("select", () => st.select(i0, big.rep));
check(st.selection!.voxels.length === big.voxels, `selection is the whole ${big.ml.toFixed(0)} mL node`);
for (const p of [0.5, 0.1, 0.01]) {
  const g = T(`rethreshold p>=${p}`, () => st.rethreshold(codeOf(p)))!;
  console.log(`  -> ${(g as { count: number }).count} voxels (${((g as { count: number }).count * st.voxelMl).toFixed(0)} mL)`);
}
const g = st.rethreshold(codeOf(0.5))!;
// cross-check the grow against a dense BFS on the codes with the same eligibility
const sp = st.sparse[st.slotOf(big.bit)], cthr = g.code;
const ok = (j: number) => { const v = st.seg[j]; if (v & 0x40) return false; const an = v & 0x0f; return (an === 0 || (v & 0x10) !== 0) && sp.get(j) >= cthr; };
const seen = new Uint8Array(st.n), s0 = st.index(...st.selection!.seed), q = [s0];
seen[s0] = 1;
const [dx, dy, dz] = st.dims;
for (let h = 0; h < q.length; h++) {
  const i = q[h], z = Math.floor(i / st.sliceVox), r = i - z * st.sliceVox, y = Math.floor(r / dx), x = r - y * dx;
  for (let oz = -1; oz <= 1; oz++) for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
    const xx = x + ox, yy = y + oy, zz = z + oz;
    if (xx < 0 || yy < 0 || zz < 0 || xx >= dx || yy >= dy || zz >= dz) continue;
    const j = (zz * dy + yy) * dx + xx;
    if (!seen[j]) { seen[j] = 1; if (ok(j)) q.push(j); }
  }
}
check(g.count === q.length, `rethreshold p>=0.5 grows ${g.count} = dense BFS ${q.length} (no ROI, no cap)`);
const before = st.anatomyMl()[big.bit];
const rec = T("commitAdjust", () => st.commitAdjust()) as { voxels: number } | null;
check(!!rec && st.selection === null && st.pending === null, "adjust committed, selection ended");
console.log(`  anatomy ${before.toFixed(0)} -> ${st.anatomyMl()[big.bit].toFixed(0)} mL`);
st.undoLast();
check(Math.abs(st.anatomyMl()[big.bit] - before) < 1e-6, "undo restores the node exactly");

// keep decision
const k = st.setKept(big.bit, i0, true);
const after = st.largeComponents(50).find((l) => l.bit === big.bit && l.voxels === big.voxels)!;
check(!!k && after.kept, "keep marks the component as a confirmed true positive");
check(st.componentAt(big.bit, i0)?.kept === true, "componentAt finds it from any voxel");
st.setKept(big.bit, i0, false);
check(!st.largeComponents(50).find((l) => l.bit === big.bit && l.voxels === big.voxels)!.kept, "unkeep takes the decision back");
st.undoLast();
check(st.largeComponents(50).find((l) => l.bit === big.bit && l.voxels === big.voxels)!.kept, "undo of unkeep restores keep");
console.log(fails ? `${fails} FAILED` : "all passed");
Deno.exit(fails ? 1 : 0);
