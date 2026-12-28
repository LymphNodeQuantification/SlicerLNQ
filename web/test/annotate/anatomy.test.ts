/** Anatomy flags (annotate/anatomy.ts): the uint8 NRRD reader, the region flag (a flag for axillary /
 *  inguinal, a note otherwise), the overlap note with its one-voxel margin (never for bowel or organs),
 *  and a case without anatomy. */
import { assert, assertEquals } from "jsr:@std/assert@1";
import { type Anatomy, type AnatomyDoc, anatomyFlags, decodeU8Nrrd, loadAnatomy, prettyLabel } from "../../annotate/anatomy.ts";
import type { Vec3i } from "../../annotate/case-state.ts";

const DIMS: Vec3i = [40, 30, 20];
const idx = (x: number, y: number, z: number) => (z * DIMS[1] + y) * DIMS[0] + x;

async function nrrd(dims: Vec3i, data: Uint8Array, gzip = true): Promise<Uint8Array> {
  const head = new TextEncoder().encode(`NRRD0004\ntype: unsigned char\ndimension: 3\nsizes: ${dims.join(" ")}\nencoding: ${gzip ? "gzip" : "raw"}\n\n`);
  const body = gzip ? new Uint8Array(await new Response(new Blob([data as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new CompressionStream("gzip"))).arrayBuffer()) : data;
  const out = new Uint8Array(head.length + body.length); out.set(head); out.set(body, head.length);
  return out;
}

/** Labels: an "aorta" box (label 7) at x 20..29; regions (factor 2): the left half inguinal (4), the right half axillary (1). */
function synthetic(): { labels: Uint8Array; regions: Uint8Array; rdims: Vec3i; doc: AnatomyDoc } {
  const labels = new Uint8Array(DIMS[0] * DIMS[1] * DIMS[2]);
  for (let z = 5; z < 15; z++) for (let y = 5; y < 25; y++) for (let x = 20; x < 30; x++) labels[idx(x, y, z)] = 7;
  const rdims: Vec3i = [20, 15, 10];
  const regions = new Uint8Array(rdims[0] * rdims[1] * rdims[2]);
  for (let z = 0; z < 10; z++) for (let y = 0; y < 15; y++) for (let x = 0; x < 20; x++) regions[(z * 15 + y) * 20 + x] = x < 10 ? 4 : 1;
  const doc: AnatomyDoc = { schema: 1, case_id: "SYN", tool: "TotalSegmentator", version: "2.18.0", created_at: "", tasks: ["total"],
    labels: { file: "anat-total.nrrd", sha256: "aaaaaaaaaaaaaaaa", names: { "7": "aorta", "8": "iliac_artery_left", "9": "small_bowel", "142": "breast" },
      categories: { "7": "vessel", "8": "vessel", "9": "gut", "142": "breast" } },
    regions: { file: "anat-regions.nrrd", sha256: "bbbbbbbbbbbbbbbb", factor: [2, 2, 2], names: { "1": "axillary", "2": "mediastinal", "3": "abdominopelvic", "4": "inguinal" }, rules: "v1" } };
  return { labels, regions, rdims, doc };
}
const BITS: Record<string, number> = { axillary: 0, mediastinal: 1, abdominopelvic: 2, inguinal: 3 };
const anatomy = (): Anatomy => {
  const s = synthetic();
  return { doc: s.doc, dims: DIMS, labels: s.labels, regions: s.regions, rdims: s.rdims,
    regionBit: [-1, 0, 1, 2, 3], notNode: [false, false, false, false, false, false, false, true, true] };
};
const box = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number) => {
  const v: number[] = [];
  for (let z = z0; z <= z1; z++) for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) v.push(idx(x, y, z));
  return Int32Array.from(v).sort();
};
const name = (b: number) => Object.keys(BITS).find((k) => BITS[k] === b)!;

Deno.test("decodeU8Nrrd: gzip and raw round trips", async () => {
  const d = new Uint8Array(DIMS[0] * DIMS[1] * DIMS[2]).map((_, i) => (i * 7) % 251);
  for (const gz of [true, false]) {
    const r = await decodeU8Nrrd(await nrrd(DIMS, d, gz));
    assertEquals(r.dims, DIMS);
    assertEquals(r.data, d);
  }
});

Deno.test("region flag: an axillary finding in the inguinal region suggests inguinal", () => {
  const A = anatomy();
  const left = box(2, 8, 2, 8, 2, 8);                                   // x < 20: the inguinal half
  const f = anatomyFlags(A, left, BITS.axillary, name);
  assertEquals(f.map((x) => x.kind), ["region"]);
  assertEquals(f[0].level, "flag", "axillary by the femur: a flag");
  assertEquals(f[0].suggest, BITS.inguinal);
  assertEquals(f[0].code, "region:inguinal");
  assert(/inguinal region \(by the femur\)/.test(f[0].text), f[0].text);
  assertEquals(anatomyFlags(A, left, BITS.inguinal, name), [], "an inguinal finding there: nothing to say");
  const right = box(30, 36, 2, 8, 2, 8);                                // x >= 20: the axillary half
  assertEquals(anatomyFlags(A, right, BITS.inguinal, name).map((x) => [x.kind, x.level]), [["region", "flag"]], "and the reverse: a flag");
});

Deno.test("region note: an abdominopelvic finding in the inguinal region is a note to check, not a flag", () => {
  const A = anatomy();
  const f = anatomyFlags(A, box(2, 8, 2, 8, 2, 8), BITS.abdominopelvic, name);
  assertEquals(f.map((x) => [x.kind, x.level]), [["region", "note"]]);
  assert(/check which group/.test(f[0].text), f[0].text);
});

Deno.test("overlap flag: inside a vessel, counted inside its one-voxel margin only", () => {
  const A = anatomy();
  const inside = box(22, 27, 8, 20, 7, 12);                             // deep in the aorta box
  const f = anatomyFlags(A, inside, BITS.axillary, name);
  const o = f.find((x) => x.kind === "overlap")!;
  assertEquals(o.code, "in:aorta");
  assertEquals(o.level, "note", "inside a vessel: a note to check");
  assertEquals(Math.round(o.frac * 100), 100);
  // a finding touching the aorta's rim only: its voxels on the rim do not count
  const rim = box(16, 20, 8, 12, 7, 12);                                // x = 20 is the aorta's first column
  assertEquals(anatomyFlags(A, rim, BITS.inguinal, name).filter((x) => x.kind === "overlap"), []);
  assertEquals(prettyLabel("iliac_artery_left"), "left iliac artery");
});

Deno.test("loadAnatomy: none (404) and a grid that does not fit are null, never a throw", async () => {
  const s = synthetic();
  const files: Record<string, Uint8Array | string> = {
    "anatomy.json": JSON.stringify(s.doc),
    "anat-total.nrrd": await nrrd(DIMS, s.labels),
    "anat-regions.nrrd": await nrrd(s.rdims, s.regions),
  };
  const get = (have: Record<string, Uint8Array | string>) => (url: string) => {
    const f = url.split("/").pop()!.split("?")[0];
    const b = have[f];
    return Promise.resolve(b == null ? new Response("no", { status: 404 }) : new Response(b as BodyInit));
  };
  const ok = await loadAnatomy(get(files), "x/SYN", DIMS, (n) => BITS[n] ?? -1);
  assert(ok, "loaded");
  assertEquals(ok!.regionBit.slice(1, 5), [0, 1, 2, 3]);
  assertEquals(ok!.notNode[7], true);
  assertEquals(!!ok!.notNode[9], false, "bowel: never flagged (the segmentation takes in nodes beside it)");
  assertEquals(ok!.notNode[142], true, "the breast (an extra task): a note, like a muscle");
  assertEquals(await loadAnatomy(get({}), "x/SYN", DIMS, (n) => BITS[n] ?? -1), null, "no anatomy.json: null");
  assertEquals(await loadAnatomy(get(files), "x/SYN", [40, 30, 21], (n) => BITS[n] ?? -1), null, "another grid: null");
  assertEquals(await loadAnatomy(get({ "anatomy.json": "{not json" }), "x/SYN", DIMS, (n) => BITS[n] ?? -1), null, "bad json: null");
});
