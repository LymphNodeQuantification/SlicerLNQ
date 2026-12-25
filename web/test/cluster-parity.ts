/**
 * clustersAt (the v2 per-model clusters) against SimpleITK's 26-connected components on real
 * payloads: every component's size, per model, at several thresholds, nothing decided.
 *
 *   deno run -A --no-check web/test/cluster-parity.ts [MED_LYMPH_001 MED_LYMPH_047 MED_LYMPH_087]
 */
import { fetchTypedNrrd } from "../annotate/nrrd-typed.ts";
import { SparseCodes } from "../annotate/residual.ts";
import { CaseState, type Meta } from "../annotate/case-state.ts";
import { codeOf } from "../annotate/quant.ts";

const root = `${Deno.env.get("HOME")}/lnq-data/web-payloads/ct_lymph_nodes/v1`;
const cases = Deno.args.length ? Deno.args : ["MED_LYMPH_001", "MED_LYMPH_047", "MED_LYMPH_087"];
const P = [0.5, 0.05, 1e-3];
const probes: { case: string; model: string; code: number }[] = [];
const ts: Record<string, number[]> = {};
for (const c of cases) {
  const meta = JSON.parse(await Deno.readTextFile(`${root}/${c}/meta.json`)) as Meta;
  const models = [...meta.models].sort((a, b) => a.bit - b.bit);
  const sparse = [];
  for (const m of models) sparse.push(SparseCodes.fromDense((await fetchTypedNrrd(`file://${root}/${c}/${m.file}`)).data as Uint16Array));
  const n = meta.grid.dims[0] * meta.grid.dims[1] * meta.grid.dims[2];
  const st = new CaseState(meta, new Uint8Array(n), sparse);
  for (let m = 0; m < models.length; m++) for (const p of P) {
    const code = codeOf(p);
    ts[`${c}|${models[m].model}|${code}`] = st.clustersAt(m, code, 1).list.map((x) => x.voxels.length);
    probes.push({ case: c, model: models[m].model, code });
  }
}
const tmp = await Deno.makeTempFile({ suffix: ".json" });
await Deno.writeTextFile(tmp, JSON.stringify(probes));
const out = await new Deno.Command(`${Deno.env.get("HOME")}/lnq-data/qc-venv/bin/python`, {
  args: ["-I", new URL("../worker/clusters_ref.py", import.meta.url).pathname, tmp], stdout: "piped", stderr: "piped",
}).output();
await Deno.remove(tmp);
if (out.code !== 0) { console.error(new TextDecoder().decode(out.stderr)); Deno.exit(1); }
const ref = JSON.parse(new TextDecoder().decode(out.stdout)) as { case: string; model: string; code: number; sizes: number[] }[];
let fail = 0, comps = 0;
for (const r of ref) {
  const t = ts[`${r.case}|${r.model}|${r.code}`];
  comps += r.sizes.length;
  if (JSON.stringify(t) !== JSON.stringify(r.sizes)) { fail++; console.log(`MISMATCH ${r.case} ${r.model} code ${r.code}: ts ${t.length} comps vs sitk ${r.sizes.length}`); }
}
console.log(`${ref.length} (case, model, threshold) probes, ${comps} components: ${fail ? `${fail} FAILED` : "every component's size identical"}`);
Deno.exit(fail ? 1 : 0);
