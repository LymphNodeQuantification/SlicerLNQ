/**
 * Phase 0 gate: does a published crop keep valid physical geometry, and does SlicerLive's
 * NRRD reader agree with the publisher about what that geometry is?
 *
 * Three independent things are checked, because a mismatch in any one of them silently
 * misplaces the segmentation overlay relative to the CT -- the failure mode that matters:
 *
 *   1. reader-vs-publisher : render/nrrd.ts's derived ijkToRAS == meta.json's ijkToRAS
 *   2. crop-vs-source      : crop index (i,j,k) maps to the same RAS point as source
 *                            index (i+ox, j+oy, k+oz)   [needs --source-meta]
 *   3. ct-vs-labels        : every payload volume shares one grid, so voxel (i,j,k) is the
 *                            same physical place in ct / pred / gt / prob
 *
 * Run:  deno run -A --config web/deno.json web/test/geometry-parity.ts <payload-dir>
 */
import { loadNrrd } from "@slicerlive/render/nrrd.ts";

const TOL = 1e-6;

interface Meta {
  case_id: string;
  anatomy: string;
  dims: [number, number, number];
  ijkToRAS: number[];
  cropOriginIJK: [number, number, number];
  files: Record<string, { name: string; bytes: number }>;
}

function fmt(m: number[]): string {
  return [0, 1, 2, 3].map((r) =>
    "  [" + m.slice(r * 4, r * 4 + 4).map((v) => v.toFixed(6).padStart(14)).join(" ") + " ]"
  ).join("\n");
}

/** Largest absolute elementwise difference between two row-major 4x4s. */
function maxDiff(a: number[], b: number[]): number {
  let d = 0;
  for (let i = 0; i < 16; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

function apply(m: number[], p: [number, number, number]): [number, number, number] {
  return [0, 1, 2].map((r) =>
    m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]
  ) as [number, number, number];
}

const dir = Deno.args[0];
if (!dir) {
  console.error("usage: geometry-parity.ts <payload-dir> [--source-ijk-to-ras <16 csv>]");
  Deno.exit(2);
}
const meta: Meta = JSON.parse(await Deno.readTextFile(`${dir}/meta.json`));
const base = `file://${await Deno.realPath(dir)}`;

let failures = 0;
const fail = (msg: string) => { console.error(`  FAIL ${msg}`); failures++; };
const pass = (msg: string) => console.log(`  ok   ${msg}`);

console.log(`payload ${meta.case_id} / ${meta.anatomy}  dims=${meta.dims.join("x")}`);

// ---- 1 + 3: read every volume, compare geometry to meta and to each other ----
const vols: Record<string, Awaited<ReturnType<typeof loadNrrd>>> = {};
for (const [role, f] of Object.entries(meta.files)) {
  vols[role] = await loadNrrd(`${base}/${f.name}`);
}

for (const [role, v] of Object.entries(vols)) {
  const d = maxDiff(v.ijkToRAS, meta.ijkToRAS);
  if (d > TOL) {
    fail(`${role}: reader ijkToRAS differs from meta.json by ${d.toExponential(3)}`);
    console.error("    reader:\n" + fmt(v.ijkToRAS) + "\n    meta:\n" + fmt(meta.ijkToRAS));
  } else {
    pass(`${role}: reader ijkToRAS matches meta.json (max diff ${d.toExponential(2)})`);
  }
  const got = v.dims.join("x");
  const want = meta.dims.join("x");
  if (got !== want) fail(`${role}: dims ${got} != meta ${want}`);
}

// every volume on one grid
const roles = Object.keys(vols);
for (const r of roles.slice(1)) {
  const d = maxDiff(vols[r].ijkToRAS, vols[roles[0]].ijkToRAS);
  if (d > TOL) fail(`${r} grid differs from ${roles[0]} by ${d.toExponential(3)}`);
}
if (roles.length > 1) pass(`all ${roles.length} volumes share one grid`);

// ---- 2: crop offset consistency, if the source matrix was supplied ----
const si = Deno.args.indexOf("--source-ijk-to-ras");
if (si >= 0) {
  const src = Deno.args[si + 1].split(",").map(Number);
  if (src.length !== 16) {
    fail("--source-ijk-to-ras needs 16 comma-separated numbers");
  } else {
    const [ox, oy, oz] = meta.cropOriginIJK;
    const probes: [number, number, number][] = [
      [0, 0, 0],
      [meta.dims[0] - 1, meta.dims[1] - 1, meta.dims[2] - 1],
      [(meta.dims[0] / 2) | 0, (meta.dims[1] / 2) | 0, (meta.dims[2] / 2) | 0],
    ];
    let worst = 0;
    for (const p of probes) {
      const here = apply(meta.ijkToRAS, p);
      const there = apply(src, [p[0] + ox, p[1] + oy, p[2] + oz]);
      worst = Math.max(worst, ...here.map((v, i) => Math.abs(v - there[i])));
    }
    if (worst > 1e-4) {
      fail(`crop offset: probe RAS differs from source by up to ${worst.toExponential(3)} mm`);
    } else {
      pass(`crop offset: probes agree with source within ${worst.toExponential(2)} mm`);
    }
  }
}

// ---- report the corner RAS so a human can sanity-check against Slicer ----
console.log(`  origin voxel (0,0,0) -> RAS ${apply(meta.ijkToRAS, [0, 0, 0]).map((v) => v.toFixed(2)).join(", ")}`);
console.log(`  label voxel counts: ${
  Object.entries(vols).filter(([r]) => r === "pred" || r === "gt")
    .map(([r, v]) => `${r}=${v.data.reduce((n, x) => n + (x > 0 ? 1 : 0), 0)}`).join(" ")
}`);

console.log(failures ? `\n${failures} FAILURE(S)` : "\nall geometry checks passed");
Deno.exit(failures ? 1 : 0);
