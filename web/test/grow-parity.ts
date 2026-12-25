/**
 * Grow parity: the browser's region growing (annotate/case-state.ts) against the independent
 * Python reference (worker/grow_ref.py, SimpleITK 26-connected components) on REAL payloads.
 * Seeds are the residual peaks the UI would snap to; thresholds sweep 1e-5..0.5. Voxel sets must
 * match exactly (count + index checksum + ends).
 *
 *   deno run -A --no-check web/test/grow-parity.ts MED_LYMPH_001 MED_LYMPH_047
 */
import { fetchTypedNrrd } from "../annotate/nrrd-typed.ts";
import { SparseCodes } from "../annotate/residual.ts";
import { CaseState, type Meta } from "../annotate/case-state.ts";
import { codeOf } from "../annotate/quant.ts";

const root = `${Deno.env.get("HOME")}/lnq-data/web-payloads/ct_lymph_nodes/v1`;
const cases = Deno.args.length ? Deno.args : ["MED_LYMPH_001", "MED_LYMPH_047"];
const probes: Record<string, unknown>[] = [];
const ts: Record<string, { count: number; sum: number; first: number[]; last: number[] }> = {};
const P = [1e-5, 1e-3, 1e-2, 0.3];

for (const c of cases) {
  const meta = JSON.parse(await Deno.readTextFile(`${root}/${c}/meta.json`)) as Meta;
  const seg0 = await fetchTypedNrrd(`file://${root}/${c}/seg0.nrrd`);
  const models = [...meta.models].sort((a, b) => a.bit - b.bit);
  const sparse = [];
  for (const m of models) sparse.push(SparseCodes.fromDense((await fetchTypedNrrd(`file://${root}/${c}/${m.file}`)).data as Uint16Array));
  const st = new CaseState(meta, seg0.data as Uint8Array, sparse);
  // seeds: the peak of each model's biggest cluster outside the labels (what a click on it grows from)
  const cands = models.map((_, m) => ({ m, c: st.clustersAt(m, codeOf(1e-3), 8).list[0] })).filter((x) => x.c)
    .map(({ m, c }) => ({ model: m, peakIjk: st.ijkOf(c.peakIdx), peak: c.peak }));
  for (const cd of cands) {
    for (const p of P) {
      const code = codeOf(p);
      const g = st.growUnbounded(cd.model, cd.peakIjk, Math.min(code, cd.peak));
      const vox = Array.from(g.voxels).sort((a, b) => a - b);
      let sum = 0;
      for (const v of vox) sum = (sum + v) % 1000000007;
      const key = `${c}|${models[cd.model].model}|${cd.peakIjk}|${Math.min(code, cd.peak)}`;
      ts[key] = { count: vox.length, sum, first: vox.slice(0, 3), last: vox.slice(-3) };
      probes.push({ case: c, model: models[cd.model].model, seed: cd.peakIjk, code: Math.min(code, cd.peak), roi_mm: null, key });
    }
  }
}
const tmp = await Deno.makeTempFile({ suffix: ".json" });
await Deno.writeTextFile(tmp, JSON.stringify(probes));
const py = new Deno.Command(`${Deno.env.get("HOME")}/lnq-data/qc-venv/bin/python`, {
  args: ["-I", new URL("../worker/grow_ref.py", import.meta.url).pathname, tmp], stdout: "piped", stderr: "piped",
});
const out = await py.output();
if (out.code !== 0) { console.error(new TextDecoder().decode(out.stderr)); Deno.exit(1); }
const ref = JSON.parse(new TextDecoder().decode(out.stdout)) as (Record<string, unknown> & { key: string; count: number; sum: number })[];
let fail = 0;
for (const r of ref) {
  const t = ts[r.key];
  const same = t.count === r.count && t.sum === r.sum && JSON.stringify(t.first) === JSON.stringify(r.first) && JSON.stringify(t.last) === JSON.stringify(r.last);
  if (!same) { fail++; console.log(`MISMATCH ${r.key}: ts ${t.count} vs py ${r.count}`); }
}
const sizes = Object.values(ts).map((t) => t.count).sort((a, b) => b - a);
console.log(`largest regions: ${sizes.slice(0, 5).join(", ")} voxels`);
console.log(`${ref.length} unbounded grow probes across ${cases.join(", ")}: ${fail ? `${fail} FAILED` : "all voxel sets identical"}`);
Deno.exit(fail ? 1 : 0);
