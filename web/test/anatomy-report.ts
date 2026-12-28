/**
 * The anatomy flag report (Steve, 2026-12-28): for every case that has anatomy (annotate/anatomy.ts),
 * every model's findings at a threshold (the basins, as the app lists them), with their region and
 * overlap flags, and the "another model is as sure" flag for comparison. Nothing leaves this machine.
 *
 *   deno run -A --no-check web/test/anatomy-report.ts [--root DIR] [--p 0.5] [--json OUT] [CASE...]
 *
 * With no cases: every case under --root with an anatomy.json.
 */
import { fetchTypedNrrd } from "../annotate/nrrd-typed.ts";
import { SparseCodes } from "../annotate/residual.ts";
import { CaseState, type Meta } from "../annotate/case-state.ts";
import { Review } from "../annotate/review.ts";
import { anatomyFlags, loadAnatomy } from "../annotate/anatomy.ts";
import { codeOf } from "../annotate/quant.ts";

const args = [...Deno.args];
const opt = (k: string, d: string) => { const i = args.indexOf(k); if (i < 0) return d; const v = args[i + 1]; args.splice(i, 2); return v; };
const root = opt("--root", `${Deno.env.get("HOME")}/lnq-data/web-payloads/ct_lymph_nodes/v1`);
const P = +opt("--p", "0.5");
const jsonOut = opt("--json", "");
let cases = args;
if (!cases.length) {
  cases = [];
  for await (const e of Deno.readDir(root)) if (e.isDirectory) { try { await Deno.stat(`${root}/${e.name}/anatomy.json`); cases.push(e.name); } catch { /* none yet */ } }
  cases.sort();
}
const fileGet = async (url: string) => {
  try { return new Response(await Deno.readFile(url.split("?")[0])); } catch { return new Response("none", { status: 404 }); }
};
type Rec = { case: string; model: string; ml: number; peak_ijk: number[]; peak_p: number; flags: string[]; region?: string; region_level?: string; overlap?: string; rival?: string };
const recs: Rec[] = [];
const ANAT = ["axillary", "mediastinal", "abdominopelvic", "inguinal"];
for (const c of cases) {
  const meta = JSON.parse(await Deno.readTextFile(`${root}/${c}/meta.json`)) as Meta;
  const models = [...meta.models].sort((a, b) => a.bit - b.bit);
  const sparse = [];
  for (const m of models) sparse.push(SparseCodes.fromDense((await fetchTypedNrrd(`file://${root}/${c}/${m.file}`)).data as Uint16Array));
  const n = meta.grid.dims[0] * meta.grid.dims[1] * meta.grid.dims[2];
  const st = new CaseState(meta, new Uint8Array(n), sparse);
  const A = await loadAnatomy(fileGet, `${root}/${c}`, st.dims, (name) => models.find((m) => m.anatomy === name)?.bit ?? -1, (m) => console.log(`  ${c}: ${m}`));
  if (!A) continue;
  const rv = new Review(st, "report");
  rv.buildBasinsNow();
  const line: string[] = [];
  for (let m = 0; m < models.length; m++) {
    rv.thr[m] = codeOf(P);
    const list = rv.unset(m).list;
    let nr = 0, no = 0, nv = 0;
    for (const f of list) {
      const fl = anatomyFlags(A, f.voxels, f.anatomy, (b) => models.find((x) => x.bit === b)?.anatomy ?? String(b));
      const riv = rv.rivals(f)[0];
      const rec: Rec = { case: c, model: models[m].anatomy, ml: +(f.voxels.length * st.voxelMl).toFixed(3), peak_ijk: st.ijkOf(f.peakIdx),
        peak_p: +(10 ** ((f.peak - 1) / (65534 / 8) - 8)).toPrecision(4), flags: fl.map((x) => x.code) };
      const r = fl.find((x) => x.kind === "region"), o = fl.find((x) => x.kind === "overlap");
      if (r) { rec.region = r.code.slice(7); rec.region_level = r.level; nr++; }
      if (o) { rec.overlap = `${o.code.slice(3)} ${Math.round(o.frac * 100)}%`; no++; }
      if (riv) { rec.rival = models[riv.slot].anatomy; nv++; }
      recs.push(rec);
    }
    line.push(`${models[m].anatomy.slice(0, 4)} ${list.length} (region ${nr}, inside ${no}, rival ${nv})`);
  }
  console.log(`${c}  ${A.doc.tool} ${A.doc.version}  regions ${JSON.stringify(A.doc.regions.factor)}: ${line.join(" · ")}`);
}
const by = (f: (r: Rec) => string | undefined) => { const m = new Map<string, number>(); for (const r of recs) { const k = f(r); if (k) m.set(k, (m.get(k) ?? 0) + 1); } return [...m].sort((a, b) => b[1] - a[1]); };
console.log(`\n${recs.length} findings at p >= ${P} in ${new Set(recs.map((r) => r.case)).size} cases`);
for (const a of ANAT) {
  const rs = recs.filter((r) => r.model === a);
  if (!rs.length) continue;
  console.log(`  ${a.padEnd(15)} ${String(rs.length).padStart(4)} findings · region ${rs.filter((r) => r.region).length} (${by((r) => (r.model === a && r.region) ? `→${r.region} ${r.region_level}` : undefined).map(([k, v]) => `${k} ${v}`).join(", ") || "-"})` +
    ` · inside ${rs.filter((r) => r.overlap).length} · rival ${rs.filter((r) => r.rival).length} · region AND rival agree ${rs.filter((r) => r.region && r.region === r.rival).length}`);
}
console.log(`  inside what: ${by((r) => r.overlap?.split(" ")[0]).map(([k, v]) => `${k} ${v}`).join(", ") || "-"}`);
if (jsonOut) await Deno.writeTextFile(jsonOut, JSON.stringify(recs, null, 1));
