/**
 * Findings that stay apart (Steve, 2026-12-27): "I would think that we would only ever get more
 * nodes as the threshold changes unless we are now conglomerating previously non-touching nodes...
 * see if we can keep them distinct, and use the posterior probability threshold to determine which
 * conglomerates to split (pick the threshold where two pixels touch and use that to label them)".
 *
 * A model's BASINS come from a priority flood over all of its stored voxels, highest code first,
 * so a finding's identity no longer depends on the threshold:
 *
 *  - each local maximum starts a basin; a voxel joins the basin of its strongest already-flooded
 *    neighbour (steepest ascent, so a boundary follows the probability valley);
 *  - when basins meet, each is SIGNIFICANT if it already has `sigVox` voxels (the size floor) and
 *    its peak stands more than `h` log10-odds above the meeting level. Significant basins stay
 *    apart for good: the meeting level is where they first touch, and below it they are split
 *    along the valley. The others are absorbed into the strongest significant one (or, when none
 *    is, into the strongest basin);
 *  - an absorbed basin that is already big enough to be listed (`floorVox`) belongs to the absorber
 *    at EVERY threshold; a smaller one only from the meeting level down (above it, a hidden speck).
 *
 * Absorption is final and significance only grows as the level falls, so lowering a threshold can
 * only add findings or grow them, never merge two or take one away. `h` keeps a node whose
 * probability merely wobbles (two maxima a few per cent apart) from being cut in two; measured on
 * MED_LYMPH_025 / 047 (web/test/basin-eval.ts, basin-shots.py): h = 0.5 separates packed nodes
 * that h = 1 merges, at the price of cutting a few small nodes in two (an extra click, not a
 * wrong label). Nodes the model fuses into one saturated blob, with no valley, stay one finding.
 *
 * DOM-free: built in a worker (lnq-annotate-basins-browser.ts) and in the Deno tests.
 */
import { ANAT_MASK, DECIDED, logitTable, type RawCluster, REJ, SEL, type Vec3i } from "./case-state.ts";
import type { SparseCodes } from "./residual.ts";

/** Valley depth (log10-odds) two basins need to stay apart: a factor of ~3 in odds. */
export const SPLIT_H = 0.5;
/** at[] of a basin absorbed at every threshold. */
const ALWAYS = 65535;

export interface Basins {
  floorVox: number; h: number; sigVox: number;
  /** Per sparse entry: the basin it was flooded into. */
  label: Int32Array;
  /** The entries in flood order (strongest band first). */
  order: Uint32Array;
  /** Per sparse entry: it touched two significant basins when it was flooded (the display draws
   *  the boundary there). */
  seam: Uint8Array;
  /** Per basin: the basin it was absorbed into (itself for a root) and the code it happened at. */
  parent: Int32Array;
  at: Uint16Array;
  /** Per basin: its own highest code and where (a global voxel index). */
  peak: Uint16Array;
  peakIdx: Uint32Array;
  count: number;
  ms: number;
}

export interface Finding extends RawCluster {
  /** The basin it is (stable at every threshold: its peak voxel is the finding's key). */
  root: number;
  /** Its voxels where it touches another finding. */
  seam: Int32Array;
}

/** Build the basins of one model's stored codes (`sp.indexRows(dims)` must have run). */
export function buildBasins(sp: SparseCodes, dims: Vec3i, floorVox: number, h = SPLIT_H, sigVox = floorVox): Basins {
  const t0 = performance.now();
  const lg = logitTable();
  const n = sp.n, idx = sp.idx, code = sp.code, rs = sp.rowStart!;
  const [dx, dy, dz] = dims;
  // entries strongest first, in bands BAND log10-odds wide and in scan order within a band: the
  // flood then walks the volume coherently instead of jumping between far voxels of nearly equal
  // code (11 M entries: 11 s -> a few). The shift in meeting levels is far below h.
  const band = bandTable(), NB = band[65535] + 1;
  const start = new Uint32Array(NB + 1);
  for (let k = 0; k < n; k++) start[NB - 1 - band[code[k]] + 1]++;
  for (let c = 1; c <= NB; c++) start[c] += start[c - 1];
  const order = new Uint32Array(n);
  for (let k = 0; k < n; k++) order[start[NB - 1 - band[code[k]]]++] = k;
  const label = new Int32Array(n).fill(-1);
  const seam = new Uint8Array(n);
  let cap = 1 << 16, B = 0;
  let uf = new Int32Array(cap), parent = new Int32Array(cap), at = new Uint16Array(cap);
  let size = new Float64Array(cap), peak = new Uint16Array(cap), peakIdx = new Uint32Array(cap);
  const grow = () => {
    cap *= 2;
    const g32 = (a: Int32Array) => { const b = new Int32Array(cap); b.set(a); return b; };
    uf = g32(uf); parent = g32(parent);
    const a2 = new Uint16Array(cap); a2.set(at); at = a2;
    const s2 = new Float64Array(cap); s2.set(size); size = s2;
    const p2 = new Uint16Array(cap); p2.set(peak); peak = p2;
    const i2 = new Uint32Array(cap); i2.set(peakIdx); peakIdx = i2;
  };
  const find = (a: number): number => { while (uf[a] !== a) { uf[a] = uf[uf[a]]; a = uf[a]; } return a; };
  const roots = new Int32Array(27);
  // where each of the 9 neighbour rows' search ended for the previous voxel: within a band the next
  // voxel is usually a little further along the same row, so the search resumes from there
  const pos = new Int32Array(9);
  let prevRow = -1, prevX = 0;
  for (let o = 0; o < n; o++) {
    const e = order[o], c = code[e], i = idx[e];
    const row = (i / dx) | 0, x = i - row * dx, z = (row / dy) | 0, y = row - z * dy;
    const resume = row === prevRow && x > prevX && x - prevX < 16;
    prevRow = row; prevX = x;
    let nr = 0, topCode = -1, topJ = -1;
    for (let oz = -1; oz <= 1; oz++) {
      const zz = z + oz;
      for (let oy = -1; oy <= 1; oy++) {
        const yy = y + oy, q = (oz + 1) * 3 + oy + 1;
        if (zz < 0 || zz >= dz || yy < 0 || yy >= dy) { pos[q] = -1; continue; }
        const rr = zz * dy + yy, s0 = rs[rr], s1 = rs[rr + 1];
        if (s0 === s1) { pos[q] = -1; continue; }
        const base = rr * dx, want = base + (x > 0 ? x - 1 : 0), last = base + (x < dx - 1 ? x + 1 : x);
        let l: number;
        if (resume && pos[q] >= 0) {
          l = pos[q];
          while (l < s1 && idx[l] < want) l++;
        } else {
          if (idx[s0] > last || idx[s1 - 1] < want) { pos[q] = -1; continue; }
          l = s0;
          let u = s1;
          while (l < u) { const mid = (l + u) >>> 1; if (idx[mid] < want) l = mid + 1; else u = mid; }
        }
        pos[q] = l;
        for (let j = l; j < s1 && idx[j] <= last; j++) {
          if (j === e || label[j] < 0) continue;
          if (code[j] > topCode) { topCode = code[j]; topJ = j; }
          const rt = find(label[j]);
          let dup = false;
          for (let q = 0; q < nr; q++) if (roots[q] === rt) { dup = true; break; }
          if (!dup) roots[nr++] = rt;
        }
      }
    }
    if (nr === 0) {
      if (B === cap) grow();
      uf[B] = B; parent[B] = B; at[B] = 0; size[B] = 1; peak[B] = c; peakIdx[B] = i;
      label[e] = B++;
      continue;
    }
    if (nr > 1) {
      const lc = lg[c];
      let nsig = 0, bestSig = -1, best = roots[0];
      for (let q = 0; q < nr; q++) {
        const r = roots[q];
        if (peak[r] > peak[best]) best = r;
        if (size[r] >= sigVox && lg[peak[r]] - lc > h) { nsig++; if (bestSig < 0 || peak[r] > peak[bestSig]) bestSig = r; }
      }
      const into = bestSig >= 0 ? bestSig : best;
      for (let q = 0; q < nr; q++) {
        const r = roots[q];
        if (r === into) continue;
        if (bestSig >= 0 && size[r] >= sigVox && lg[peak[r]] - lc > h) continue;   // significant: stays apart
        uf[r] = into; parent[r] = into; at[r] = size[r] >= floorVox ? ALWAYS : c; size[into] += size[r];
      }
      if (nsig > 1) seam[e] = 1;
    }
    const target = find(label[topJ]);
    label[e] = target;
    size[target]++;
  }
  return { floorVox, h, sigVox, label, seam, order, parent: parent.slice(0, B), at: at.slice(0, B), peak: peak.slice(0, B),
    peakIdx: peakIdx.slice(0, B), count: B, ms: performance.now() - t0 };
}

const BAND = 0.05;        // log10-odds: a tenth of SPLIT_H
let BANDS: Uint16Array | null = null;
/** Per code, its flooding band: floor(log10-odds / BAND), from 0 (weakest). */
function bandTable(): Uint16Array {
  if (BANDS) return BANDS;
  const lg = logitTable();
  BANDS = new Uint16Array(65536);
  for (let k = 0; k < 65536; k++) BANDS[k] = Math.max(0, Math.floor((lg[k] - lg[0]) / BAND));
  return BANDS;
}

/** How many entries of the flood order come before every entry with code < c (a prefix of
 *  `order` holds every entry >= c, plus a few of the same band below it). */
function prefixFor(B: Basins, sp: SparseCodes, c: number): number {
  const band = bandTable(), bc = band[Math.max(0, Math.min(65535, c))], order = B.order, code = sp.code;
  let l = 0, u = order.length;               // first entry in a weaker band than c's
  while (l < u) { const mid = (l + u) >>> 1; if (band[code[order[mid]]] >= bc) l = mid + 1; else u = mid; }
  return l;
}

/** Per basin, the group it is in at threshold code c (itself when it is still on its own there). */
export function groupsAt(B: Basins, c: number): Int32Array {
  const eff = new Int32Array(B.count).fill(-1), stack: number[] = [];
  for (let b = 0; b < B.count; b++) {
    if (eff[b] >= 0) continue;
    let a = b;
    while (eff[a] < 0 && B.parent[a] !== a && B.at[a] >= c) { stack.push(a); a = B.parent[a]; }
    const r = eff[a] >= 0 ? eff[a] : a;
    eff[a] = r;
    while (stack.length) eff[stack.pop()!] = r;
  }
  return eff;
}

/**
 * The findings at threshold code c: each group with its voxels >= c that no cluster has decided
 * or holds for editing (SEL). A group whose own peak has been decided is left out: its rim at a
 * lower threshold is not a new finding (the decision froze its extent). Groups under `minVox` are
 * only counted (`hidden`). Largest first; voxels in ascending index order.
 */
export function findingsAt(B: Basins, sp: SparseCodes, seg: Uint8Array, dims: Vec3i, c: number, minVox = 1):
  { list: Finding[]; hidden: number; entries: number; ms: number } {
  const t0 = performance.now();
  const dx = dims[0], dy = dims[1];
  const eff = groupsAt(B, c);
  const P = prefixFor(B, sp, c), order = B.order, code = sp.code, sidx = sp.idx;
  // few entries above c: walk the flood order's prefix and sort each finding after; many: one pass
  // in index order (the voxels come out ascending)
  const byPrefix = P < sp.n / 8, N = byPrefix ? P : sp.n;
  const cnt = new Float64Array(B.count), ns = new Float64Array(B.count);
  let entries = 0;
  for (let o = 0; o < N; o++) {
    const k = byPrefix ? order[o] : o;
    if (code[k] < c) continue;
    if (seg[sidx[k]] & (DECIDED | SEL)) continue;
    const g = eff[B.label[k]];
    cnt[g]++; entries++;
    if (B.seam[k]) ns[g]++;
  }
  const out: (Finding | null)[] = new Array(B.count).fill(null);
  const fill = new Int32Array(B.count), sfill = new Int32Array(B.count);
  let hidden = 0;
  for (let g = 0; g < B.count; g++) {
    if (!cnt[g]) continue;
    if (seg[B.peakIdx[g]] & (DECIDED | SEL)) continue;
    if (cnt[g] < minVox) { hidden++; continue; }
    out[g] = { voxels: new Int32Array(cnt[g]), seam: new Int32Array(ns[g]), peak: 0, peakIdx: B.peakIdx[g], root: g,
      lo: [Infinity, Infinity, Infinity], hi: [-1, -1, -1] };
  }
  for (let o = 0; o < N; o++) {
    const k = byPrefix ? order[o] : o, q = code[k];
    if (q < c) continue;
    const i = sidx[k];
    if (seg[i] & (DECIDED | SEL)) continue;
    const g = eff[B.label[k]], f = out[g];
    if (!f) continue;
    f.voxels[fill[g]++] = i;
    if (B.seam[k]) f.seam[sfill[g]++] = i;
    if (q > f.peak) { f.peak = q; f.peakIdx = i; }
    const row = (i / dx) | 0, x = i - row * dx, z = (row / dy) | 0, y = row - z * dy;
    if (x < f.lo[0]) f.lo[0] = x; if (x > f.hi[0]) f.hi[0] = x;
    if (y < f.lo[1]) f.lo[1] = y; if (y > f.hi[1]) f.hi[1] = y;
    if (z < f.lo[2]) f.lo[2] = z; if (z > f.hi[2]) f.hi[2] = z;
  }
  const list = out.filter((x): x is Finding => !!x);
  if (byPrefix) for (const f of list) { f.voxels.sort(); f.seam.sort(); }   // flood order -> ascending index
  list.sort((a, b) => b.voxels.length - a.voxels.length || b.peak - a.peak);
  return { list, hidden, entries, ms: performance.now() - t0 };
}

/** The group voxel i belongs to at code c, or -1 when the model stored nothing there. */
export function groupOf(B: Basins, sp: SparseCodes, i: number, c: number): number {
  const k = sp.lowerBound(i);
  if (k >= sp.n || sp.idx[k] !== i) return -1;
  let a = B.label[k];
  while (B.parent[a] !== a && B.at[a] >= c) a = B.parent[a];
  return a;
}

/**
 * The extent of group `g` at code c, for the editor's local threshold: its voxels >= c that are
 * free (no decision; one held for editing, SEL, counts as free). Like growUnbounded, but it stays
 * inside the finding's own basin, so lowering a local threshold never runs into a neighbour.
 */
export function groupVoxels(B: Basins, sp: SparseCodes, seg: Uint8Array, dims: Vec3i, g: number, c: number):
  { voxels: Int32Array; peak: number; peakIdx: number; lo: Vec3i; hi: Vec3i } {
  const dx = dims[0], dy = dims[1];
  const inG = new Uint8Array(B.count);
  const eff = groupsAt(B, c);
  for (let b = 0; b < B.count; b++) if (eff[b] === g) inG[b] = 1;
  const free = (v: number) => !(v & REJ) && (!(v & ANAT_MASK) || !!(v & SEL));
  let n = 0;
  for (let k = 0; k < sp.n; k++) if (sp.code[k] >= c && inG[B.label[k]] && free(seg[sp.idx[k]])) n++;
  const voxels = new Int32Array(n);
  const lo: Vec3i = [Infinity, Infinity, Infinity], hi: Vec3i = [-1, -1, -1];
  let peak = 0, peakIdx = -1;
  n = 0;
  for (let k = 0; k < sp.n; k++) {
    const q = sp.code[k];
    if (q < c || !inG[B.label[k]]) continue;
    const i = sp.idx[k];
    if (!free(seg[i])) continue;
    voxels[n++] = i;
    if (q > peak) { peak = q; peakIdx = i; }
    const row = (i / dx) | 0, x = i - row * dx, z = (row / dy) | 0, y = row - z * dy;
    if (x < lo[0]) lo[0] = x; if (x > hi[0]) hi[0] = x;
    if (y < lo[1]) lo[1] = y; if (y > hi[1]) hi[1] = y;
    if (z < lo[2]) lo[2] = z; if (z > hi[2]) hi[2] = z;
  }
  return { voxels, peak, peakIdx, lo, hi };
}

/** The arrays of a Basins, for postMessage (transferred). */
export function basinBuffers(B: Basins): Transferable[] {
  return [B.label.buffer, B.seam.buffer, B.order.buffer, B.parent.buffer, B.at.buffer, B.peak.buffer, B.peakIdx.buffer] as Transferable[];
}
