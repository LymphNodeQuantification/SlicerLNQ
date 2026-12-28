/**
 * Anatomy from a whole-body segmentation, for plausibility flags (Steve, 2026-12-28): "an axillary
 * node should never be by a femur", and a "node" mostly inside the aorta or the bowel is suspect.
 *
 * Per case, next to the model codes (SlicerLNQ-Chronicler ops/segmentator/ts_runner.py writes them
 * as each case finishes; a case without them simply has no anatomy flags):
 *   anatomy.json       tool + version, the label names and what each structure is (its category),
 *                      the regions' names and their grid factor
 *   anat-total.nrrd    uint8 labels on the CT's own grid (TotalSegmentator `total`, inferred at 1.5 mm)
 *   anat-regions.nrrd  uint8 on a coarse grid (an integer factor of the CT's): which lymph-node group
 *                      a place belongs to (0 none, else regions.names)
 *
 * Two flags per finding:
 *   region   most of it (>= REGION_FRAC) lies in another group's region: "⚠ ing. region"
 *   overlap  a share (>= OVERLAP_FRAC) of it lies INSIDE a structure that is not a node (bone,
 *            vessel, heart, muscle, lung, airway, nervous; breast and fluid from the extra tasks:
 *            the axillary tail, pericardial fluid in the recesses), counting only voxels whose six
 *            neighbours have the same label (the segmentation is 1.5 mm: its rim is uncertain)
 *
 * The segmentation is a help, not the truth: it has no lymph-node label (Steve, 2026-12-28). So only an
 * axillary finding in the inguinal region, or the reverse, is a FLAG (level "flag": easy to miss, and the
 * femur, humerus and scapula are near-certain). Everything else is a NOTE for the reader to check (level
 * "note"): a region next door (the abdominopelvic / inguinal line is the inguinal ligament, which CT does
 * not show), or lying inside a vessel, the heart, a muscle. The bowel and the solid organs are not
 * flagged at all: on the first reads every such "overlap" was a node the segmentation had taken in
 * (peripancreatic, mesenteric, by the duodenum).
 */
import type { Vec3i } from "./case-state.ts";

export const REGION_FRAC = 0.5;
export const OVERLAP_FRAC = 0.3;
export const NOT_NODE = new Set(["bone", "vessel", "heart", "muscle", "lung", "airway", "nervous", "breast", "fluid"]);
/** The region mix-ups worth a flag (the rest are notes): the two groups in fat by a long bone. */
const FLAG_PAIRS = new Set(["axillary|inguinal", "inguinal|axillary"]);
const WHERE: Record<string, string> = {
  axillary: "by the humerus and scapula", inguinal: "by the femur", mediastinal: "in the mediastinum", abdominopelvic: "in the abdomen or pelvis",
};

export interface AnatomyDoc {
  schema: number; case_id: string; tool: string; version: string; created_at: string; tasks: string[];
  labels: { file: string; sha256: string; names: Record<string, string>; categories: Record<string, string> };
  regions: { file: string; sha256: string; factor: Vec3i; names: Record<string, string>; rules: string };
  resolution?: string;
}
export interface Anatomy {
  doc: AnatomyDoc;
  dims: Vec3i;
  labels: Uint8Array;
  regions: Uint8Array;
  rdims: Vec3i;
  /** Per region code: the anatomy bit of the group it belongs to (-1: none / a group with no model). */
  regionBit: number[];
  /** Per label: is it a structure a node cannot be (NOT_NODE)? */
  notNode: boolean[];
}
export interface AnatFlag {
  kind: "region" | "overlap";
  /** "flag": shown as a warning, and the suggested group's button is marked; "note": shown quietly, to check. */
  level: "flag" | "note";
  /** For the list row. */
  short: string;
  /** For the editor. */
  text: string;
  /** region: the group's anatomy bit it suggests. */
  suggest?: number;
  /** overlap: the label it lies in, and the share. */
  label?: number;
  frac: number;
  /** A code for the saved review ("region:inguinal", "in:aorta"). */
  code: string;
}

/** A gzip/raw uint8 NRRD's header fields and its voxels (streamed into one buffer, no float copy). */
export async function decodeU8Nrrd(bytes: Uint8Array): Promise<{ dims: Vec3i; data: Uint8Array; fields: Record<string, string> }> {
  let end = -1;
  for (let i = 0; i + 1 < bytes.length && i < 65536; i++) if (bytes[i] === 0x0a && bytes[i + 1] === 0x0a) { end = i + 2; break; }
  if (end < 0) throw new Error("NRRD: no header terminator");
  const lines = new TextDecoder("latin1").decode(bytes.subarray(0, end)).split("\n");
  if (!lines[0].startsWith("NRRD")) throw new Error("NRRD: bad magic");
  const f: Record<string, string> = {};
  for (const ln of lines.slice(1)) { const m = ln.match(/^([^:#]+):=?\s*(.*)$/); if (m) f[m[1].trim().toLowerCase()] = m[2].trim(); }
  const type = (f["type"] ?? "").toLowerCase();
  if (!["uchar", "unsigned char", "uint8", "uint8_t"].includes(type)) throw new Error(`NRRD: expected uint8, got "${type}"`);
  const dims = (f["sizes"] ?? "").split(/\s+/).map(Number) as Vec3i;
  if (dims.length !== 3 || dims.some((d) => !(d > 0))) throw new Error(`NRRD: bad sizes "${f["sizes"]}"`);
  const n = dims[0] * dims[1] * dims[2];
  const data = new Uint8Array(n);
  const enc = (f["encoding"] ?? "raw").toLowerCase();
  if (enc === "raw") { if (bytes.length - end < n) throw new Error("NRRD: short data"); data.set(bytes.subarray(end, end + n)); }
  else if (enc === "gzip" || enc === "gz") {
    const rd = new Blob([bytes.slice(end) as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream("gzip")).getReader();
    let at = 0;
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      const take = Math.min(value.length, n - at);
      data.set(value.subarray(0, take), at);
      at += take;
    }
    if (at < n) throw new Error(`NRRD: short data (${at} < ${n})`);
  } else throw new Error(`NRRD: unsupported encoding "${enc}"`);
  return { dims, data, fields: f };
}

/** The case's anatomy, or null when it has none yet (or it does not fit this case's grid). Never throws. */
export async function loadAnatomy(get: (url: string, init?: RequestInit) => Promise<Response>, base: string, dims: Vec3i,
  bitOfAnatomy: (name: string) => number, log: (m: string) => void = () => {}): Promise<Anatomy | null> {
  try {
    const r = await get(`${base}/anatomy.json`, { cache: "no-store" });
    if (!r.ok) { log(`anatomy: none for this case (${r.status})`); return null; }
    const doc = await r.json() as AnatomyDoc;
    if (doc.schema !== 1) { log(`anatomy: schema ${doc.schema} not understood`); return null; }
    const bytes = async (file: string, sha: string) => {
      const q = await get(`${base}/${file}?v=${sha.slice(0, 12)}`);
      if (!q.ok) throw new Error(`${file}: HTTP ${q.status}`);
      return new Uint8Array(await q.arrayBuffer());
    };
    const [lb, rb] = await Promise.all([bytes(doc.labels.file, doc.labels.sha256), bytes(doc.regions.file, doc.regions.sha256)]);
    const L = await decodeU8Nrrd(lb);
    if (L.dims.some((d, a) => d !== dims[a])) { log(`anatomy: labels ${L.dims} do not fit the CT ${dims}`); return null; }
    const R = await decodeU8Nrrd(rb);
    const fct = doc.regions.factor;
    if (R.dims.some((d, a) => d !== Math.ceil(dims[a] / fct[a]))) { log(`anatomy: regions ${R.dims} do not fit the CT ${dims} / ${fct}`); return null; }
    const regionBit: number[] = [];
    for (const [k, name] of Object.entries(doc.regions.names)) regionBit[+k] = bitOfAnatomy(name);
    const notNode: boolean[] = [];
    for (const [k, cat] of Object.entries(doc.labels.categories)) notNode[+k] = NOT_NODE.has(cat);
    return { doc, dims, labels: L.data, regions: R.data, rdims: R.dims, regionBit, notNode };
  } catch (err) {
    log(`anatomy: not loaded (${(err as Error).message})`);
    return null;
  }
}

/** A structure's name for people: "iliac_artery_left" -> "left iliac artery". */
export function prettyLabel(name: string): string {
  let n = name.replace(/_/g, " ");
  const side = n.match(/ (left|right)$/);
  if (side) n = `${side[1]} ${n.slice(0, -side[0].length)}`;
  return n;
}

/** The anatomy flags of a finding of anatomy bit `cls` with these voxels (ascending indices). */
export function anatomyFlags(A: Anatomy, voxels: Int32Array, cls: number, groupName: (bit: number) => string): AnatFlag[] {
  const out: AnatFlag[] = [];
  if (!voxels.length) return out;
  const [dx, dy, dz] = A.dims, sxy = dx * dy, [fx, fy, fz] = A.doc.regions.factor, [rx, ry] = A.rdims;
  const regionCount = new Float64Array(256), inLabel = new Float64Array(256);
  const lab = A.labels;
  for (let k = 0; k < voxels.length; k++) {
    const i = voxels[k], x = i % dx, y = Math.floor(i / dx) % dy, z = Math.floor(i / sxy);
    regionCount[A.regions[(Math.floor(z / fz) * ry + Math.floor(y / fy)) * rx + Math.floor(x / fx)]]++;
    const l = lab[i];
    if (l && A.notNode[l] && x > 0 && x < dx - 1 && y > 0 && y < dy - 1 && z > 0 && z < dz - 1 &&
      lab[i - 1] === l && lab[i + 1] === l && lab[i - dx] === l && lab[i + dx] === l && lab[i - sxy] === l && lab[i + sxy] === l) inLabel[l]++;
  }
  const n = voxels.length;
  // region: where most of it lies, when that is another group's region
  let best = 0;
  for (let r = 1; r < 256; r++) if (regionCount[r] > (best ? regionCount[best] : 0)) best = r;
  if (best > 0 && regionCount[best] / n >= REGION_FRAC) {
    const bit = A.regionBit[best] ?? -1, name = A.doc.regions.names[String(best)] ?? `region ${best}`;
    if (bit >= 0 && bit !== cls) {
      const pc = Math.round(100 * regionCount[best] / n), own = groupName(cls);
      const level = FLAG_PAIRS.has(`${own}|${name}`) ? "flag" : "note";
      const where = `${pc} % of it lies in the ${name} region (${WHERE[name] ?? name}), not the ${own} one.`;
      out.push({ kind: "region", level, short: `${name.slice(0, 3)}. region`, frac: regionCount[best] / n, suggest: bit, code: `region:${name}`,
        text: level === "flag" ? `${where} If it is ${/^[aeiou]/.test(name) ? "an" : "a"} ${name} node, accept it as ${name}.`
          : `${where} Near the boundary the regions are rough: check which group it belongs to.` });
    }
  }
  // overlap: inside a structure a node cannot be
  let bl = 0;
  for (let l = 1; l < 256; l++) if (inLabel[l] > inLabel[bl]) bl = l;
  if (bl > 0 && inLabel[bl] / n >= OVERLAP_FRAC) {
    const nm = A.doc.labels.names[String(bl)] ?? `label ${bl}`, cat = A.doc.labels.categories[String(bl)] ?? "";
    const pc = Math.round(100 * inLabel[bl] / n);
    out.push({ kind: "overlap", level: "note", short: `${pc}% ${prettyLabel(nm)}`, frac: inLabel[bl] / n, label: bl, code: `in:${nm}`,
      text: `${pc} % of it lies inside the ${prettyLabel(nm)} (${cat}, by ${A.doc.tool}, which has no lymph-node label): check that it is a node.` });
  }
  return out;
}

/** The region code at voxel i (0 none). */
export function regionAt(A: Anatomy, i: number): number {
  const [dx, dy] = A.dims, sxy = dx * dy, [fx, fy, fz] = A.doc.regions.factor, [rx, ry] = A.rdims;
  const x = i % dx, y = Math.floor(i / dx) % dy, z = Math.floor(i / sxy);
  return A.regions[(Math.floor(z / fz) * ry + Math.floor(y / fy)) * rx + Math.floor(x / fx)];
}
/** What the probe says at voxel i: the structure (if any) and the region (if any). */
export function anatomyAt(A: Anatomy, i: number): { label: number; name: string | null; category: string | null; region: string | null } {
  const l = A.labels[i], r = regionAt(A, i);
  return { label: l, name: l ? prettyLabel(A.doc.labels.names[String(l)] ?? `label ${l}`) : null,
    category: l ? A.doc.labels.categories[String(l)] ?? null : null, region: r ? A.doc.regions.names[String(r)] ?? null : null };
}

/** An RGBA colour per label (256 x 4), by what the structure is: bone ivory, arteries red, veins blue,
 *  heart dark red, organs browns, gut ochre, muscle rose, lung pale blue, airway cyan, nervous violet,
 *  breast pink, fluid aqua;
 *  each label a little different from its neighbours. Alpha is the caller's. */
export function anatomyColors(A: Anatomy): Uint8Array {
  const lut = new Uint8Array(256 * 4);
  const hsl = (h: number, s: number, l: number) => {
    const k = (n: number) => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
    const f = (n: number) => l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
    return [f(0), f(8), f(4)].map((v) => Math.round(v * 255));
  };
  for (const [k, name] of Object.entries(A.doc.labels.names)) {
    const l = +k, cat = A.doc.labels.categories[k] ?? "other", j = ((l * 37) % 11) - 5;
    const vein = /vena|vein|portal/.test(name);
    const [h, s, li] = cat === "bone" ? [45 + j, 0.35, 0.8] : cat === "vessel" ? (vein ? [215 + 2 * j, 0.7, 0.55] : [5 + j, 0.75, 0.55])
      : cat === "heart" ? [355, 0.6, 0.45] : cat === "organ" ? [25 + 3 * j, 0.55, 0.55] : cat === "gut" ? [40 + 2 * j, 0.7, 0.55]
      : cat === "muscle" ? [345 + j, 0.45, 0.5] : cat === "lung" ? [195 + j, 0.5, 0.75] : cat === "airway" ? [180, 0.6, 0.6]
      : cat === "nervous" ? [275 + j, 0.45, 0.65] : cat === "breast" ? [325, 0.55, 0.78] : cat === "fluid" ? [172, 0.55, 0.62]
      : [120 + 4 * j, 0.35, 0.55];
    const [r, g, b] = hsl(((h % 360) + 360) % 360, s, li);
    lut.set([r, g, b, 255], l * 4);
  }
  return lut;
}
