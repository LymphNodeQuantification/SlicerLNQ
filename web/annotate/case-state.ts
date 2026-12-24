/**
 * The working state of one case in LNQ Annotate: the four per-anatomy binary segmentations
 * (one bit each in a Uint8 volume), the per-model residual codes, the node points, undo, and the
 * timestamped event log.
 *
 * Bits:  0 axillary  1 mediastinal  2 abdominopelvic  3 inguinal   (saved, one .seg.nrrd each)
 *        4 selected node            5 grow preview                 (display only, never saved)
 *        6 rejected (removed FP = explicit TN)                     (saved as a hard-negative mask)
 *        7 added by the annotator (not in the model's p>=0.5 output) (display provenance)
 *
 * "Residual" for model m at voxel i = code_m(i) if no anatomy bit is set at i (or i is in the
 * selected node, when re-thresholding it), else 0. Muted models (an anatomy the annotator cleared
 * as all-TN) contribute no residual.
 *
 * LNQ-local by design; generic pieces (labelmap undo, box uploads) are candidates for SlicerLive.
 */
import { SparseCodes } from "./residual.ts";

export const ANAT_MASK = 0x0f;
export const SEL = 0x10;
export const PREVIEW = 0x20;
/** Voxels the annotator removed as a false positive: an explicit true negative. Excluded from the
 *  residual (so a rejected blob does not come back as a candidate) and saved as a hard-negative
 *  mask; never part of any anatomy's label. */
export const REJ = 0x40;
/** Voxels the annotator ADDED (grow, re-threshold expansion, paint, reassign): drawn in a brighter
 *  shade of the anatomy colour so the model's own p>=0.5 output stays distinguishable. Display
 *  provenance only; recomputed on reload as (saved plane AND NOT seg0 plane). */
export const NEW = 0x80;
const KEEP = ANAT_MASK | 0x40 | 0x80;   // what undo restores

export type Vec3i = [number, number, number];

const EMPTY_RUNS = new Int32Array(0);
const EMPTY_SEEN = new Uint8Array(0);

export interface ModelInfo {
  bit: number;
  model: string;
  anatomy: string;
  snomed: string;
  term: string;
  color: [number, number, number];
  file: string;
}

export interface MetaPoint {
  bit: number;
  anatomy: string;
  model: string;
  seed_ijk: Vec3i;
  peak_code: number;
  voxels: number;
  ml: number;
  bbox: { lo: Vec3i; hi: Vec3i };
  short_mm: number;
  long_mm: number;
}

export interface Meta {
  case_id: string;
  worker_version: string;
  quant: { id: string; storage_floor: number; storage_floor_code: number };
  grid: { dims: Vec3i; spacing: [number, number, number]; ijkToRAS: number[]; origin_lps: number[]; direction_lps: number[] };
  ct: { url: string; size: number; header: Record<string, string> };
  models: (ModelInfo & { peak_code: number; counts: Record<string, number> })[];
  seg0: { file: string; sha256: string };
  anatomy_ml: Record<string, number>;
  fp_flags: string[];
  "residual_bbox_1e-6": { lo: Vec3i; hi: Vec3i } | null;
  auto_points: MetaPoint[];
  contested: (MetaPoint & { codes: Record<string, number>; assigned: string | null })[];
}

/** A node the annotator touched (or an auto node): keyed by a point, logged on save. */
export interface NodeRecord {
  id: string;
  action: "add" | "adjust" | "delete" | "reassign" | "paint" | "keep" | "unkeep" | "restore";
  bit: number;
  anatomy: string;
  model: string | null;
  seed_ijk: Vec3i;
  click_ijk?: Vec3i;
  code: number | null;       // threshold code (grow/adjust)
  p_lo: number | null;
  peak_code: number | null;
  voxels: number;
  ml: number;
  leak?: boolean;
  t: number;
}

export interface EventRec { seq: number; t: number; kind: string; [k: string]: unknown }

interface UndoRec { label: string; idx: Int32Array; old: Uint8Array; nodesLen: number; muted: boolean[] }

export interface GrowResult {
  bit: number;
  model: string;
  seed: Vec3i;
  code: number;
  peak: number;
  voxels: Int32Array;        // global indices
  count: number;
  touchesEdge: boolean;
  capped: boolean;
  box: { lo: Vec3i; hi: Vec3i };
}

export class CaseState {
  readonly dims: Vec3i;
  readonly n: number;
  readonly sliceVox: number;
  readonly seg: Uint8Array;
  readonly spacing: [number, number, number];
  readonly voxelMl: number;
  readonly models: ModelInfo[];
  readonly sparse: SparseCodes[];
  muted: boolean[] = [false, false, false, false];
  readonly nodes: NodeRecord[] = [];
  readonly events: EventRec[] = [];
  private seq = 0;
  private undo: UndoRec[] = [];
  readonly dirty = new Set<number>();         // anatomy bits changed since last save
  readonly cleared = new Set<number>();
  rejDirty = false;
  /** Boxes whose labels changed since the last GPU sync. */
  readonly changedBoxes: { lo: Vec3i; hi: Vec3i }[] = [];
  pending: GrowResult | null = null;
  selection: { bit: number; seed: Vec3i; voxels: Int32Array; code: number; nodeIndex: number } | null = null;
  private nodeCounter = 0;

  constructor(readonly meta: Meta, seg0: Uint8Array, sparse: SparseCodes[]) {
    this.dims = meta.grid.dims;
    this.n = this.dims[0] * this.dims[1] * this.dims[2];
    this.sliceVox = this.dims[0] * this.dims[1];
    this.seg = seg0;
    this.spacing = meta.grid.spacing;
    this.voxelMl = (this.spacing[0] * this.spacing[1] * this.spacing[2]) / 1000;
    this.models = [...meta.models].sort((a, b) => a.bit - b.bit);
    this.sparse = sparse;
    for (const sp of sparse) sp.indexRows(this.dims);
  }

  // ── indexing ──────────────────────────────────────────────────────────────
  index(x: number, y: number, z: number) { return (z * this.dims[1] + y) * this.dims[0] + x; }
  ijkOf(i: number): Vec3i {
    const z = Math.floor(i / this.sliceVox), r = i - z * this.sliceVox, y = Math.floor(r / this.dims[0]);
    return [r - y * this.dims[0], y, z];
  }
  inside(x: number, y: number, z: number) {
    return x >= 0 && y >= 0 && z >= 0 && x < this.dims[0] && y < this.dims[1] && z < this.dims[2];
  }

  // ── events (timestamped, mrson-op shaped so they can become SessionStore logs later) ──
  log(kind: string, data: Record<string, unknown> = {}) {
    this.events.push({ seq: ++this.seq, t: Date.now(), kind, ...data });
  }

  /** Residual code of model slot m at voxel i (0 where labelled, unless allowSel and in the selection). */
  residual(m: number, i: number, allowSel = false, allowRej = false): number {
    if (this.muted[m]) return 0;
    const v = this.seg[i];
    if ((v & REJ) && !allowRej) return 0;
    if ((v & ANAT_MASK) !== 0 && !(allowSel && (v & SEL))) return 0;
    return this.sparse[m].get(i);
  }

  /** Strongest residual within `radiusMm` of a voxel: the seed a click snaps to. */
  snap(c: Vec3i, radiusMm = 3, allowSel = false, allowRej = false): { seed: Vec3i; m: number; code: number } | null {
    const r = this.spacing.map((s) => Math.max(0, Math.ceil(radiusMm / s)));
    let best = 0, bm = -1, bs: Vec3i = c;
    for (let dz = -r[2]; dz <= r[2]; dz++) for (let dy = -r[1]; dy <= r[1]; dy++) for (let dx = -r[0]; dx <= r[0]; dx++) {
      const mmD = Math.hypot(dx * this.spacing[0], dy * this.spacing[1], dz * this.spacing[2]);
      if (mmD > radiusMm + 1e-6) continue;
      const x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
      if (!this.inside(x, y, z)) continue;
      const i = this.index(x, y, z);
      for (let m = 0; m < 4; m++) {
        const q = this.residual(m, i, allowSel, allowRej);
        if (q > best) { best = q; bm = m; bs = [x, y, z]; }
      }
    }
    return bm < 0 ? null : { seed: bs, m: bm, code: best };
  }

  /**
   * Region growing on model m's residual: the 26-connected component of {code >= c} that
   * contains the seed, over voxels that are unlabelled or in the current selection, inside a
   * hard ROI box (roiMm half-width) and a voxel cap. Exact integer comparisons on Python's codes,
   * so web/worker/grow_ref.py reproduces the same voxel set.
   */
  grow(m: number, seed: Vec3i, c: number, roiMm = 30, cap = 150_000, box?: { lo: Vec3i; hi: Vec3i },
    opt: { passBit?: number; allowRej?: boolean } = {}): GrowResult {
    // passBit: voxels already in THIS anatomy are part of the node (so the extent shown is the
    // whole node, existing voxels included); other anatomies always block. allowRej: an explicit
    // click may grow over voxels previously removed as false positives.
    const passMask = opt.passBit === undefined ? 0 : 1 << opt.passBit;
    const half = this.spacing.map((s) => Math.max(1, Math.ceil(roiMm / s)));
    const lo: Vec3i = [0, 0, 0], hi: Vec3i = [0, 0, 0];
    for (let a = 0; a < 3; a++) {
      lo[a] = Math.max(0, box ? box.lo[a] : seed[a] - half[a]);
      hi[a] = Math.min(this.dims[a] - 1, box ? box.hi[a] : seed[a] + half[a]);
    }
    const bx = hi[0] - lo[0] + 1, by = hi[1] - lo[1] + 1, bz = hi[2] - lo[2] + 1, bn = bx * by * bz;
    const codes = this.roiCodes(m, lo, hi, bn);
    const seen = new Uint8Array(bn);
    const queue = new Int32Array(Math.min(bn, cap + 27));
    const out: number[] = [];
    let touchesEdge = false, capped = false;
    const L = (x: number, y: number, z: number) => ((z - lo[2]) * by + (y - lo[1])) * bx + (x - lo[0]);
    const ok = (x: number, y: number, z: number, li: number) => {
      if (codes[li] < c || this.muted[m]) return false;
      const v = this.seg[this.index(x, y, z)];
      if ((v & REJ) && !opt.allowRej) return false;
      const an = v & ANAT_MASK;
      return an === 0 || (v & SEL) !== 0 || (an & passMask) !== 0;
    };
    const s0 = L(seed[0], seed[1], seed[2]);
    let qh = 0, qt = 0;
    if (ok(seed[0], seed[1], seed[2], s0)) { seen[s0] = 1; queue[qt++] = s0; }
    while (qh < qt) {
      const li = queue[qh++];
      const z = Math.floor(li / (bx * by)) + lo[2], r = li % (bx * by), y = Math.floor(r / bx) + lo[1], x = (r % bx) + lo[0];
      out.push(this.index(x, y, z));
      if (x === lo[0] || y === lo[1] || z === lo[2] || x === hi[0] || y === hi[1] || z === hi[2]) {
        // An edge of the volume itself is not a leak; only the ROI box's interior edges are.
        if ((x === lo[0] && lo[0] > 0) || (x === hi[0] && hi[0] < this.dims[0] - 1) ||
            (y === lo[1] && lo[1] > 0) || (y === hi[1] && hi[1] < this.dims[1] - 1) ||
            (z === lo[2] && lo[2] > 0) || (z === hi[2] && hi[2] < this.dims[2] - 1)) touchesEdge = true;
      }
      if (out.length >= cap) { capped = true; break; }
      for (let dz = -1; dz <= 1; dz++) {
        const zz = z + dz; if (zz < lo[2] || zz > hi[2]) continue;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy; if (yy < lo[1] || yy > hi[1]) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx; if (xx < lo[0] || xx > hi[0]) continue;
            const nl = L(xx, yy, zz);
            if (seen[nl]) continue;
            seen[nl] = 1;
            if (ok(xx, yy, zz, nl) && qt < queue.length) queue[qt++] = nl;
          }
        }
      }
    }
    return {
      bit: this.models[m].bit, model: this.models[m].model, seed, code: c,
      peak: codes[s0], voxels: Int32Array.from(out), count: out.length, touchesEdge, capped, box: { lo, hi },
    };
  }

  /**
   * Region growing limited ONLY by the edge of the scan: no ROI box and no voxel cap, so the result
   * is exactly the 26-connected component of {code >= c} (over the allowed voxels) containing the
   * seed, however large (a 4 L conglomerate included). Fast path: a dense 40 mm window; when the
   * component never reaches the window's interior edge it already is the whole component.
   * Otherwise a run-based flood straight over the sparse codes (floodRuns: work proportional to the
   * component's x-runs, no dense visited mask). `skipWindow` goes straight to the flood (a node
   * known to be bigger than the window).
   */
  growUnbounded(m: number, seed: Vec3i, c: number, opt: { passBit?: number; allowRej?: boolean } = {}, skipWindow = false): GrowResult {
    if (!skipWindow) {
      const fast = this.grow(m, seed, c, 40, 4_000_000, undefined, opt);
      if (!fast.touchesEdge && !fast.capped) return fast;
    }
    const passMask = opt.passBit === undefined ? 0 : 1 << opt.passBit;
    const allowRej = !!opt.allowRej;
    const sp = this.sparse[m], rs = sp.rowStart!, seg = this.seg, dx = this.dims[0];
    const scratch = new Int32Array(dx + 2);
    const rowRuns = (r: number): Int32Array => {
      const s0 = rs[r], s1 = rs[r + 1];
      if (s0 === s1) return EMPTY_RUNS;
      const base = r * dx;
      let n = 0, x0 = -1, prev = -2;
      for (let p = s0; p < s1; p++) {
        if (sp.code[p] < c) continue;
        const i = sp.idx[p], v = seg[i];
        if ((v & REJ) && !allowRej) continue;
        const an = v & ANAT_MASK;
        if (an !== 0 && !(v & SEL) && !(an & passMask)) continue;
        const x = i - base;
        if (x !== prev + 1) { if (x0 >= 0) { scratch[n++] = x0; scratch[n++] = prev; } x0 = x; }
        prev = x;
      }
      if (x0 >= 0) { scratch[n++] = x0; scratch[n++] = prev; }
      return n ? scratch.slice(0, n) : EMPTY_RUNS;
    };
    const f = this.muted[m] ? null : this.floodRuns(seed, rowRuns);
    const voxels = f ? f.voxels : new Int32Array(0);
    return { bit: this.models[m].bit, model: this.models[m].model, seed, code: c, peak: sp.get(this.index(...seed)),
             voxels, count: voxels.length, touchesEdge: false, capped: false,
             box: f && voxels.length ? { lo: f.lo, hi: f.hi } : { lo: seed, hi: seed } };
  }

  /**
   * 26-connected flood over maximal x-runs of an eligibility predicate, extracted lazily per (y,z)
   * row by `rowRuns` (flat [x0, x1, x0, x1, ...], sorted). Two runs in neighbouring rows touch when
   * their x ranges overlap after widening by one voxel. No voxel cap and no dense mask; the cost is
   * proportional to the component's runs and the rows around it.
   */
  private floodRuns(seed: Vec3i, rowRuns: (row: number) => Int32Array): { voxels: Int32Array; lo: Vec3i; hi: Vec3i } {
    const [dx, dy, dz] = this.dims;
    const runs: (Int32Array | undefined)[] = new Array(dy * dz);
    const seen: (Uint8Array | undefined)[] = new Array(dy * dz);
    const load = (r: number): Int32Array => {
      let a = runs[r];
      if (a === undefined) { a = runs[r] = rowRuns(r); seen[r] = a.length ? new Uint8Array(a.length >> 1) : EMPTY_SEEN; }
      return a;
    };
    const lo: Vec3i = [seed[0], seed[1], seed[2]], hi: Vec3i = [seed[0], seed[1], seed[2]];
    const r0 = seed[2] * dy + seed[1];
    const a0 = load(r0);
    let k0 = -1;
    for (let k = 0; k < a0.length; k += 2) if (a0[k] <= seed[0] && seed[0] <= a0[k + 1]) { k0 = k >> 1; break; }
    if (k0 < 0) return { voxels: new Int32Array(0), lo, hi };
    let qr = new Int32Array(4096), qk = new Int32Array(4096), qt = 0;
    const push = (r: number, k: number) => {
      if (qt === qr.length) {
        const nr = new Int32Array(qt * 2), nk = new Int32Array(qt * 2);
        nr.set(qr); nk.set(qk); qr = nr; qk = nk;
      }
      qr[qt] = r; qk[qt] = k; qt++;
    };
    seen[r0]![k0] = 1;
    push(r0, k0);
    let total = 0;
    for (let h = 0; h < qt; h++) {
      const r = qr[h], k = qk[h], a = runs[r]!;
      const xs = a[2 * k], xe = a[2 * k + 1];
      total += xe - xs + 1;
      const z = (r / dy) | 0, y = r - z * dy;
      if (xs < lo[0]) lo[0] = xs; if (xe > hi[0]) hi[0] = xe;
      if (y < lo[1]) lo[1] = y; if (y > hi[1]) hi[1] = y;
      if (z < lo[2]) lo[2] = z; if (z > hi[2]) hi[2] = z;
      for (let oz = -1; oz <= 1; oz++) {
        const zz = z + oz; if (zz < 0 || zz >= dz) continue;
        for (let oy = -1; oy <= 1; oy++) {
          if (oz === 0 && oy === 0) continue;          // same row: maximal runs never touch
          const yy = y + oy; if (yy < 0 || yy >= dy) continue;
          const rr = zz * dy + yy, b = load(rr), nb = b.length >> 1;
          if (!nb) continue;
          const sn = seen[rr]!;
          let l = 0, u = nb;                            // first run ending at or after xs - 1
          while (l < u) { const mid = (l + u) >> 1; if (b[2 * mid + 1] < xs - 1) l = mid + 1; else u = mid; }
          for (let j = l; j < nb && b[2 * j] <= xe + 1; j++) if (!sn[j]) { sn[j] = 1; push(rr, j); }
        }
      }
    }
    const voxels = new Int32Array(total);
    let n = 0;
    for (let h = 0; h < qt; h++) {
      const r = qr[h], a = runs[r]!, k = qk[h], base = r * dx;
      for (let x = a[2 * k], xe = a[2 * k + 1]; x <= xe; x++) voxels[n++] = base + x;
    }
    return { voxels, lo, hi };
  }

  /** Model slot m's highest code over a voxel list, and where (one row search per x-run). */
  peakIn(m: number, vox: Int32Array): { code: number; i: number } {
    const sp = this.sparse[m], dx = this.dims[0];
    let best = 0, bi = vox.length ? vox[0] : -1;
    for (let k = 0; k < vox.length;) {
      let e = k;
      while (e + 1 < vox.length && vox[e + 1] === vox[e] + 1 && vox[e + 1] % dx !== 0) e++;
      for (let p = sp.lowerBound(vox[k]); p < sp.n && sp.idx[p] <= vox[e]; p++) if (sp.code[p] > best) { best = sp.code[p]; bi = sp.idx[p]; }
      k = e + 1;
    }
    return { code: best, i: bi };
  }
  /** The ROI box codes are cached: a slider drag re-grows the same box many times. */
  private roiCache: { key: string; codes: Uint16Array } | null = null;
  private roiCodes(m: number, lo: Vec3i, hi: Vec3i, bn: number): Uint16Array {
    const key = `${m}:${lo}:${hi}`;
    if (this.roiCache?.key === key) return this.roiCache.codes;
    const codes = new Uint16Array(bn);
    this.sparse[m].extractBox(this.dims, lo, hi, codes);
    this.roiCache = { key, codes };
    return codes;
  }

  // ── preview / selection painting (display bits only) ─────────────────────────
  private boxOf(voxels: Int32Array): { lo: Vec3i; hi: Vec3i } | null {
    if (voxels.length === 0) return null;
    const dx = this.dims[0], sv = this.sliceVox;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -1, y1 = -1, z1 = -1;
    for (let k = 0; k < voxels.length; k++) {
      const i = voxels[k], z = (i / sv) | 0, r = i - z * sv, y = (r / dx) | 0, x = r - y * dx;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    return { lo: [x0, y0, z0], hi: [x1, y1, z1] };
  }
  private markBox(voxels: Int32Array, extra?: { lo: Vec3i; hi: Vec3i } | null) {
    const b = this.boxOf(voxels);
    if (b) this.changedBoxes.push(b);
    if (extra) this.changedBoxes.push(extra);
  }
  /** True when a change since the last GPU sync touched anatomy/REJ bits (the residual display
   *  is masked by them; preview/selection changes never need it recomputed). */
  residDirty = false;
  private setBits(voxels: Int32Array, set: number, clear: number) {
    if ((set | clear) & (ANAT_MASK | REJ)) this.residDirty = true;
    for (let k = 0; k < voxels.length; k++) { const i = voxels[k]; this.seg[i] = (this.seg[i] & ~clear) | set; }
    this.markBox(voxels);
  }

  showPreview(g: GrowResult | null) {
    if (this.pending) this.setBits(this.pending.voxels, 0, PREVIEW);
    this.pending = g;
    if (g) this.setBits(g.voxels, PREVIEW, 0);
  }

  // ── undoable edits ───────────────────────────────────────────────────────────
  private record(label: string, voxels: Int32Array) {
    if (this.stroke) {            // a paint/erase stroke is ONE undo step: keep each voxel's first value
      for (let k = 0; k < voxels.length; k++) if (!this.stroke.has(voxels[k])) this.stroke.set(voxels[k], this.seg[voxels[k]] & KEEP);
      return;
    }
    const old = new Uint8Array(voxels.length);
    for (let k = 0; k < voxels.length; k++) old[k] = this.seg[voxels[k]] & KEEP;
    this.pushUndo({ label, idx: voxels, old, nodesLen: this.nodes.length, muted: [...this.muted] });
  }
  /** Undo steps dropped off the bottom of the stack (it keeps the last 200). */
  private undoDropped = 0;
  private pushUndo(u: UndoRec) {
    this.undo.push(u);
    if (this.undo.length > 200) { this.undo.shift(); this.undoDropped++; }
  }
  private stroke: Map<number, number> | null = null;
  private strokeLabel = "";
  private strokeNodes = 0;
  beginStroke(label: string) { this.stroke = new Map(); this.strokeLabel = label; this.strokeNodes = this.nodes.length; }
  endStroke() {
    const m = this.stroke;
    this.stroke = null;
    if (!m || !m.size) return;
    const idx = new Int32Array(m.size), old = new Uint8Array(m.size);
    let k = 0;
    for (const [i, v] of m) { idx[k] = i; old[k] = v; k++; }
    this.pushUndo({ label: this.strokeLabel, idx, old, nodesLen: this.strokeNodes, muted: [...this.muted] });
  }
  /** A paint/erase stroke is open (beginStroke without endStroke yet). */
  get stroking(): boolean { return this.stroke !== null; }

  /** Undo position: an edit session remembers it so Cancel can revert everything it did. It counts
   *  steps ever pushed (minus undone), so it keeps rising when the stack is full and old steps drop
   *  off; Cancel reverts while it is above the edit's mark AND a step is left to undo. */
  undoDepth(): number { return this.undoDropped + this.undo.length; }

  undoLast(): string | null {
    const u = this.undo.pop();
    if (!u) return null;
    this.clearSelection();
    this.showPreview(null);
    for (let k = 0; k < u.idx.length; k++) { const i = u.idx[k]; this.seg[i] = (this.seg[i] & ~KEEP) | u.old[k]; }
    this.residDirty = true;
    this.markBox(u.idx);
    this.nodes.length = u.nodesLen;
    this.muted = u.muted;
    this.log("undo", { label: u.label });
    this.rejDirty = true;
    for (const m of this.models) this.dirty.add(m.bit);
    return u.label;
  }

  private stats(voxels: Int32Array) {
    return { voxels: voxels.length, ml: +(voxels.length * this.voxelMl).toFixed(4) };
  }

  commitPending(): NodeRecord | null {
    const g = this.pending;
    if (!g || g.count === 0) { this.showPreview(null); return null; }
    this.record("add node", g.voxels);
    this.residDirty = true;
    const mask = 1 << g.bit;
    let added = 0;
    for (let k = 0; k < g.voxels.length; k++) {
      const i = g.voxels[k], had = this.seg[i] & mask;
      this.seg[i] = (this.seg[i] & ~(PREVIEW | REJ)) | mask | (had ? 0 : NEW);
      if (!had) added++;
    }
    this.markBox(g.voxels);
    this.pending = null;
    const m = this.models.find((x) => x.bit === g.bit)!;
    const rec: NodeRecord = {
      id: `n${++this.nodeCounter}`, action: "add", bit: g.bit, anatomy: m.anatomy, model: g.model,
      seed_ijk: g.seed, code: g.code, p_lo: null, peak_code: g.peak, ...this.stats(g.voxels),
      leak: g.touchesEdge || g.capped, t: Date.now(), added_voxels: added,
    } as NodeRecord;
    this.nodes.push(rec);
    this.dirty.add(g.bit);
    this.log("commit", { node: rec.id, bit: g.bit, code: g.code, voxels: g.count, seed: g.seed });
    return rec;
  }

  /** The 26-connected component of anatomy `bit` containing voxel i: the whole component, no cap
   *  (run-based flood over the label rows). */
  component(bit: number, i0: number): Int32Array { return this.componentOf(1 << bit, i0); }
  /** The 26-connected component of voxels with any of `mask`'s bits (e.g. REJ) containing i0. */
  componentOf(mask: number, i0: number): Int32Array {
    if (!(this.seg[i0] & mask)) return new Int32Array(0);
    const dx = this.dims[0], seg = this.seg, scratch = new Int32Array(dx + 2);
    return this.floodRuns(this.ijkOf(i0), (r) => {
      const base = r * dx;
      let n = 0, x0 = -1;
      for (let x = 0; x < dx; x++) {
        if (seg[base + x] & mask) { if (x0 < 0) x0 = x; }
        else if (x0 >= 0) { scratch[n++] = x0; scratch[n++] = x - 1; x0 = -1; }
      }
      if (x0 >= 0) { scratch[n++] = x0; scratch[n++] = dx - 1; }
      return n ? scratch.slice(0, n) : EMPTY_RUNS;
    }).voxels;
  }

  /** Which anatomy bit is at voxel i (lowest set bit), or -1. */
  bitAt(i: number): number {
    const v = this.seg[i] & ANAT_MASK;
    for (let b = 0; b < 4; b++) if (v & (1 << b)) return b;
    return -1;
  }

  deleteAt(i: number, click: Vec3i): NodeRecord | null {
    const bit = this.bitAt(i);
    if (bit < 0) return null;
    this.clearSelection();
    const comp = this.component(bit, i);
    this.record("delete node", comp);
    this.setBits(comp, REJ, (1 << bit) | NEW);
    this.rejDirty = true;
    const m = this.models.find((x) => x.bit === bit)!;
    const rec: NodeRecord = {
      id: `n${++this.nodeCounter}`, action: "delete", bit, anatomy: m.anatomy, model: m.model,
      seed_ijk: click, click_ijk: click, code: null, p_lo: null, peak_code: this.sparse[this.slotOf(bit)].get(i),
      ...this.stats(comp), t: Date.now(),
    };
    this.nodes.push(rec);
    this.dirty.add(bit);
    this.log("delete", { node: rec.id, bit, voxels: comp.length, click });
    return rec;
  }

  slotOf(bit: number) { return this.models.findIndex((m) => m.bit === bit); }

  /**
   * JEI-style split (after Beichel's Just-Enough-Interaction "splitting"): a confluent component
   * is cut along the probability VALLEY between its peaks, and only the basin under the click is
   * removed. Priority-flood watershed on the anatomy's model codes, highest first; two basins that
   * meet are merged when the lower peak rises less than `h` above the meeting level (its
   * "dynamic"), so noise maxima do not fragment a node. Depth is measured in log10-ODDS, not
   * log p: inside a segmented node p saturates near 1, where log p compresses a real valley
   * (0.999 -> 0.6 is only 0.2 decade of p but 2.8 decades of odds). Returns null when there is only one basin
   * (no valley: the caller removes the whole component, or the annotator uses paint/erase).
   */
  splitBasin(bit: number, i0: number, comp: Int32Array, h = 1.0 /* log10-odds: a factor of 10 in odds */):
    { remove: Int32Array; keep: number; basins: number } | null {
    const lg = logitTable();
    if (comp.length < 2 || comp.length > 3_000_000) return null;
    const b = this.boxOf(comp)!;
    const bx = b.hi[0] - b.lo[0] + 1, by = b.hi[1] - b.lo[1] + 1, bz = b.hi[2] - b.lo[2] + 1;
    const codes = new Uint16Array(bx * by * bz);
    this.sparse[this.slotOf(bit)].extractBox(this.dims, b.lo, b.hi, codes);
    const L = (i: number) => { const p = this.ijkOf(i); return ((p[2] - b.lo[2]) * by + (p[1] - b.lo[1])) * bx + (p[0] - b.lo[0]); };
    const inComp = new Int32Array(bx * by * bz).fill(-1);       // local voxel -> position in comp
    for (let k = 0; k < comp.length; k++) inComp[L(comp[k])] = k;
    // counting sort of component voxels by code, descending
    const count = new Uint32Array(65537);
    const cv = new Uint16Array(comp.length);
    for (let k = 0; k < comp.length; k++) { cv[k] = codes[L(comp[k])]; count[cv[k] + 1]++; }
    for (let c = 1; c <= 65536; c++) count[c] += count[c - 1];
    const order = new Int32Array(comp.length);
    for (let k = 0; k < comp.length; k++) order[count[cv[k]]++] = k;
    const label = new Int32Array(comp.length).fill(-1);
    const parent: number[] = [], peak: number[] = [];
    const find = (a: number): number => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    for (let o = comp.length - 1; o >= 0; o--) {
      const k = order[o], c = cv[k];
      const li = L(comp[k]);
      const z = Math.floor(li / (bx * by)), r = li % (bx * by), y = Math.floor(r / bx), x = r % bx;
      const roots: number[] = [];
      for (let oz = -1; oz <= 1; oz++) for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        if (!ox && !oy && !oz) continue;
        const xx = x + ox, yy = y + oy, zz = z + oz;
        if (xx < 0 || yy < 0 || zz < 0 || xx >= bx || yy >= by || zz >= bz) continue;
        const nk = inComp[(zz * by + yy) * bx + xx];
        if (nk < 0 || label[nk] < 0) continue;
        const rt = find(label[nk]);
        if (!roots.includes(rt)) roots.push(rt);
      }
      if (!roots.length) { const id = parent.length; parent.push(id); peak.push(c); label[k] = id; continue; }
      roots.sort((a, bb) => peak[bb] - peak[a]);
      const top = roots[0];
      for (let q = 1; q < roots.length; q++) {
        const rt = roots[q];
        if (lg[peak[rt]] - lg[c] < h) parent[rt] = top;   // shallow valley: same node
      }
      label[k] = top;
    }
    const kc = inComp[L(i0)];
    if (kc < 0) return null;
    const target = find(label[kc]);
    const roots = new Set<number>();
    for (let k = 0; k < comp.length; k++) roots.add(find(label[k]));
    if (roots.size < 2) return null;
    const rm: number[] = [];
    for (let k = 0; k < comp.length; k++) if (find(label[k]) === target) rm.push(comp[k]);
    return { remove: Int32Array.from(rm), keep: comp.length - rm.length, basins: roots.size };
  }

  /** Remove the clicked part of a node: the valley-split basin when the component has more than
   *  one, else the whole component. */
  removeAt(i: number, click: Vec3i): (NodeRecord & { split: boolean; kept: number }) | null {
    const bit = this.bitAt(i);
    if (bit < 0) return null;
    this.clearSelection();
    const comp = this.component(bit, i);
    const sp = this.splitBasin(bit, i, comp);
    const rm = sp ? sp.remove : comp;
    this.record(sp ? "split-remove" : "delete node", rm);
    this.setBits(rm, REJ, (1 << bit) | NEW);
    this.rejDirty = true;
    const m = this.models.find((x) => x.bit === bit)!;
    const rec = {
      id: `n${++this.nodeCounter}`, action: "delete" as const, bit, anatomy: m.anatomy, model: m.model,
      seed_ijk: click, click_ijk: click, code: null, p_lo: null, peak_code: this.sparse[this.slotOf(bit)].get(i),
      ...this.stats(rm), t: Date.now(), split: !!sp, kept: sp ? sp.keep : 0,
    };
    this.nodes.push(rec);
    this.dirty.add(bit);
    this.log(sp ? "split-remove" : "delete", { node: rec.id, bit, voxels: rm.length, kept: rec.kept, basins: sp?.basins ?? 1, click });
    return rec;
  }

  clearAnatomy(bit: number): number {
    this.clearSelection();
    this.showPreview(null);
    const mask = 1 << bit;
    let n = 0;
    for (let i = 0; i < this.n; i++) if (this.seg[i] & mask) n++;
    const idx = new Int32Array(n);
    let k = 0;
    for (let i = 0; i < this.n; i++) if (this.seg[i] & mask) idx[k++] = i;
    this.record(`clear ${this.models[this.slotOf(bit)].anatomy}`, idx);
    this.setBits(idx, 0, mask | NEW);
    this.muted[this.slotOf(bit)] = true;
    this.cleared.add(bit);
    this.dirty.add(bit);
    this.log("clear-anatomy", { bit, voxels: n });
    return n;
  }

  /** Select the node under voxel i: its component gets the SEL bit; the slider re-thresholds it. */
  select(i: number, click: Vec3i): boolean {
    const bit = this.bitAt(i);
    if (bit < 0) return false;
    this.clearSelection();
    const comp = this.component(bit, i);
    this.setBits(comp, SEL, 0);
    // seed = the model's peak voxel inside the node
    const pk = this.peakIn(this.slotOf(bit), comp);
    const seedI = pk.code > 0 ? pk.i : i;
    this.selection = { bit, seed: this.ijkOf(seedI), voxels: comp, code: 0, nodeIndex: -1 };
    this.log("select", { bit, voxels: comp.length, click, seed: this.selection.seed });
    return true;
  }

  /** Bounding box of a voxel list (for drawing the selection outline box). */
  bbox(voxels: Int32Array) { return this.boxOf(voxels); }

  clearSelection() {
    if (!this.selection) return;
    this.setBits(this.selection.voxels, 0, SEL);
    this.selection = null;
  }

  /** Re-threshold the selected node on its own model, as a PREVIEW: the node itself is unchanged
   *  until commitAdjust (a slider drag is then one undo step, however many ticks it had). The
   *  regrown region is limited only by the scan edge and by other labelled voxels. */
  rethreshold(code: number): GrowResult | null {
    const s = this.selection;
    if (!s) return null;
    const m = this.slotOf(s.bit);
    const peak = this.sparse[m].get(this.index(...s.seed));
    // code 0 would accept every voxel: a node with no model probability is paint/erase only
    if (code <= 0 || peak <= 0) return null;
    const g = this.growUnbounded(m, s.seed, Math.min(code, peak), {}, s.voxels.length > 300_000);
    s.code = g.code;
    this.showPreview(g);
    return g;
  }

  /** Apply the re-threshold preview to the selected node: one undo step covering the old voxels
   *  and the new extent, a node record, and the selection ends. */
  commitAdjust(): NodeRecord | null {
    const s = this.selection, g = this.pending;
    if (!s || !g) { this.showPreview(null); return null; }
    const all = new Int32Array(s.voxels.length + g.voxels.length);
    all.set(s.voxels); all.set(g.voxels, s.voxels.length);
    this.record("adjust node", all);
    const mask = 1 << s.bit, seg = this.seg;
    // old voxels outside the new extent leave the node; the ones inside just lose SEL
    for (let k = 0; k < s.voxels.length; k++) {
      const i = s.voxels[k];
      seg[i] = seg[i] & PREVIEW ? seg[i] & ~SEL : seg[i] & ~(mask | SEL | NEW);
    }
    let added = 0;
    for (let k = 0; k < g.voxels.length; k++) {
      const i = g.voxels[k], v = seg[i];
      if (!(v & mask)) added++;
      seg[i] = (v & ~(PREVIEW | SEL | REJ)) | mask | (v & mask ? 0 : NEW);
    }
    this.residDirty = true;
    this.markBox(s.voxels, g.box);
    this.pending = null;
    this.selection = null;
    const md = this.models[this.slotOf(s.bit)];
    const rec: NodeRecord = {
      id: `n${++this.nodeCounter}`, action: "adjust", bit: s.bit, anatomy: md.anatomy, model: md.model,
      seed_ijk: s.seed, code: g.code, p_lo: null, peak_code: g.peak, ...this.stats(g.voxels),
      leak: g.touchesEdge || g.capped, t: Date.now(), added_voxels: added, removed_voxels: s.voxels.length - (g.voxels.length - added),
    } as NodeRecord;
    this.nodes.push(rec);
    this.dirty.add(s.bit);
    this.log("adjust", { node: rec.id, bit: s.bit, code: g.code, voxels: g.count, was: s.voxels.length, seed: s.seed });
    return rec;
  }

  reassignSelection(bit: number): boolean {
    const s = this.selection;
    if (!s || s.bit === bit) return false;
    this.record("reassign", s.voxels);
    this.setBits(s.voxels, (1 << bit) | NEW, 1 << s.bit);
    this.dirty.add(s.bit); this.dirty.add(bit);
    const m = this.models[this.slotOf(bit)];
    this.nodes.push({
      id: `n${++this.nodeCounter}`, action: "reassign", bit, anatomy: m.anatomy, model: null, seed_ijk: s.seed,
      code: null, p_lo: null, peak_code: null, ...this.stats(s.voxels), t: Date.now(),
    });
    this.log("reassign", { from: s.bit, to: bit, voxels: s.voxels.length });
    s.bit = bit;
    return true;
  }

  /** Paint a disc (radius mm) on one slice orientation into `bit` (erase when bit < 0 clears all). */
  paintDisc(center: Vec3i, radiusMm: number, axis: 0 | 1 | 2, bit: number, erase: boolean) {
    const r = this.spacing.map((s) => Math.ceil(radiusMm / s));
    const vox: number[] = [];
    for (let d2 = -r[(axis + 2) % 3]; d2 <= r[(axis + 2) % 3]; d2++) for (let d1 = -r[(axis + 1) % 3]; d1 <= r[(axis + 1) % 3]; d1++) {
      const p: Vec3i = [...center] as Vec3i;
      p[(axis + 1) % 3] += d1; p[(axis + 2) % 3] += d2;
      const mm = Math.hypot(d1 * this.spacing[(axis + 1) % 3], d2 * this.spacing[(axis + 2) % 3]);
      if (mm > radiusMm || !this.inside(...p)) continue;
      const i = this.index(...p);
      // Paint never overwrites another anatomy; erase clears only the chosen anatomy (or all).
      if (!erase && (this.seg[i] & ANAT_MASK & ~(1 << bit)) !== 0) continue;
      vox.push(i);
    }
    const idx = Int32Array.from(vox);
    if (idx.length === 0) return 0;
    this.record(erase ? "erase" : "paint", idx);
    if (erase) this.setBits(idx, 0, (bit >= 0 ? (1 << bit) : ANAT_MASK) | NEW);
    else this.setBits(idx, (1 << bit) | NEW, REJ);
    if (bit >= 0) this.dirty.add(bit); else for (let b = 0; b < 4; b++) this.dirty.add(b);
    return idx.length;
  }

  /** Candidates: 26-connected components of the masked max residual >= c outside every
   *  segmentation, via union-find over the sparse entries (sorted merge of the 4 models). */
  candidates(c: number, limit = 300, maxEntries = 1_500_000, minVoxels = 8):
    { list: Candidate[]; entries: number; tooMany: boolean } {
    // merge entries >= c that lie outside the segmentations, keeping the max model per voxel
    const lists = this.sparse.map((s, m) => ({ s, m, p: 0 }));
    const idx: number[] = [], code: number[] = [], model: number[] = [];
    let total = 0;
    for (const l of lists) {
      if (this.muted[l.m]) continue;
      for (let k = 0; k < l.s.n; k++) if (l.s.code[k] >= c && !(this.seg[l.s.idx[k]] & (ANAT_MASK | REJ))) total++;
    }
    if (total > maxEntries) return { list: [], entries: total, tooMany: true };
    const byIdx = new Map<number, number>();
    for (const l of lists) {
      if (this.muted[l.m]) continue;
      const s = l.s;
      for (let k = 0; k < s.n; k++) {
        const q = s.code[k];
        if (q < c) continue;
        const i = s.idx[k];
        if (this.seg[i] & (ANAT_MASK | REJ)) continue;
        const at = byIdx.get(i);
        if (at === undefined) { byIdx.set(i, idx.length); idx.push(i); code.push(q); model.push(l.m); }
        else if (q > code[at]) { code[at] = q; model[at] = l.m; }
      }
    }
    const N = idx.length;
    const parent = new Int32Array(N);
    for (let k = 0; k < N; k++) parent[k] = k;
    const find = (a: number): number => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    const [dx, dy, dz] = this.dims;
    for (let k = 0; k < N; k++) {
      const i = idx[k];
      const z = Math.floor(i / this.sliceVox), r = i - z * this.sliceVox, y = Math.floor(r / dx), x = r - y * dx;
      // the 13 "backward" neighbours suffice for union-find
      for (let oz = -1; oz <= 0; oz++) for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        if (oz === 0 && (oy > 0 || (oy === 0 && ox >= 0))) continue;
        const xx = x + ox, yy = y + oy, zz = z + oz;
        if (xx < 0 || yy < 0 || zz < 0 || xx >= dx || yy >= dy || zz >= dz) continue;
        const j = byIdx.get((zz * dy + yy) * dx + xx);
        if (j === undefined) continue;
        const ra = find(k), rb = find(j);
        if (ra !== rb) parent[ra] = rb;
      }
    }
    const comps = new Map<number, Candidate>();
    for (let k = 0; k < N; k++) {
      const root = find(k);
      let cd = comps.get(root);
      const p = this.ijkOf(idx[k]);
      if (!cd) {
        cd = { peak: 0, peakIjk: p, model: model[k], voxels: 0, lo: [...p] as Vec3i, hi: [...p] as Vec3i, ml: 0, rim: false };
        comps.set(root, cd);
      }
      cd.voxels++;
      // a "rim" candidate touches an existing segmentation: it extends a node rather than being
      // a separate missed one (re-threshold that node instead)
      if (!cd.rim) {
        const [x, y, z] = p;
        for (let oz = -1; oz <= 1 && !cd.rim; oz++) for (let oy = -1; oy <= 1 && !cd.rim; oy++) for (let ox = -1; ox <= 1; ox++) {
          const xx = x + ox, yy = y + oy, zz = z + oz;
          if (xx < 0 || yy < 0 || zz < 0 || xx >= dx || yy >= dy || zz >= dz) continue;
          if (this.seg[(zz * dy + yy) * dx + xx] & ANAT_MASK) { cd.rim = true; break; }
        }
      }
      if (code[k] > cd.peak) { cd.peak = code[k]; cd.peakIjk = p; cd.model = model[k]; }
      for (let a = 0; a < 3; a++) { if (p[a] < cd.lo[a]) cd.lo[a] = p[a]; if (p[a] > cd.hi[a]) cd.hi[a] = p[a]; }
    }
    const list = [...comps.values()].filter((cd) => cd.voxels >= minVoxels);
    for (const cd of list) cd.ml = +(cd.voxels * this.voxelMl).toFixed(3);
    list.sort((a, b) => Number(a.rim) - Number(b.rim) || b.peak - a.peak || b.voxels - a.voxels);
    return { list: list.slice(0, limit), entries: N, tooMany: false };
  }

  /**
   * Candidate nodes at threshold c: 26-connected components of the max model probability
   * (UNMASKED, all un-muted models; removed-FP voxels excluded) that are node-sized and overlap
   * the existing segmentation by Dice <= maxDice, where Dice = 2|C∩S| / (|C| + |C∩S|) with S the
   * segmented voxels inside the component. That lists both missed nodes (Dice 0) and nodes the
   * 0.5 cut under-segments (the component at this threshold is much larger than the label).
   * Run-length connected components over the sorted sparse entries, so even millions of voxels
   * label in well under a second.
   */
  candidatesAt(c: number, minMl = 0.05, maxMl = 50, maxDice = 0.5, maxEntries = 9_000_000):
    { list: Candidate2[]; entries: number; tooMany: boolean; components: number } {
    const L = this.sparse.map((s, m) => ({ s, m, p: 0 })).filter((l) => !this.muted[l.m]);
    let total = 0;
    for (const l of L) for (let k = 0; k < l.s.n; k++) if (l.s.code[k] >= c) total++;
    if (total > maxEntries) return { list: [], entries: total, tooMany: true, components: 0 };
    const idx = new Uint32Array(total), code = new Uint16Array(total), mdl = new Uint8Array(total);
    const adv = (l: typeof L[0]) => { while (l.p < l.s.n && l.s.code[l.p] < c) l.p++; };
    L.forEach(adv);
    let n = 0;
    for (;;) {
      let bi = 0xffffffff;
      for (const l of L) if (l.p < l.s.n && l.s.idx[l.p] < bi) bi = l.s.idx[l.p];
      if (bi === 0xffffffff) break;
      let mc = 0, mm = 0;
      for (const l of L) {
        if (l.p < l.s.n && l.s.idx[l.p] === bi) {
          if (l.s.code[l.p] > mc) { mc = l.s.code[l.p]; mm = l.m; }
          l.p++; adv(l);
        }
      }
      if (this.seg[bi] & REJ) continue;
      idx[n] = bi; code[n] = mc; mdl[n] = mm; n++;
    }
    const [dx, dy] = this.dims;
    // runs along x
    const rs = new Int32Array(n), re = new Int32Array(n), rrow = new Int32Array(n);
    let R = 0;
    for (let k = 0; k < n; k++) {
      const i = idx[k];
      if (R === 0 || i !== idx[k - 1] + 1 || i % dx === 0) { rs[R] = k; rrow[R] = Math.floor(i / dx); R++; }
      re[R - 1] = k;
    }
    const rowFirst = new Map<number, number>();
    for (let r = 0; r < R; r++) if (!rowFirst.has(rrow[r])) rowFirst.set(rrow[r], r);
    const parent = new Int32Array(R);
    for (let r = 0; r < R; r++) parent[r] = r;
    const find = (a: number): number => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    for (let r = 0; r < R; r++) {
      const row = rrow[r], z = Math.floor(row / dy), y = row - z * dy;
      const xs = idx[rs[r]] % dx, xe = idx[re[r]] % dx;
      const nbr = [[z, y - 1], [z - 1, y - 1], [z - 1, y], [z - 1, y + 1]];
      for (const [zz, yy] of nbr) {
        if (zz < 0 || yy < 0 || yy >= dy) continue;
        const nr = zz * dy + yy;
        const f = rowFirst.get(nr);
        if (f === undefined) continue;
        for (let q = f; q < R && rrow[q] === nr; q++) {
          const qs = idx[rs[q]] % dx, qe = idx[re[q]] % dx;
          if (qs <= xe + 1 && qe >= xs - 1) { const a = find(r), b = find(q); if (a !== b) parent[a] = b; }
        }
      }
    }
    const comps = new Map<number, Candidate2>();
    for (let r = 0; r < R; r++) {
      const root = find(r);
      let cd = comps.get(root);
      const row = rrow[r], z = Math.floor(row / dy), y = row - z * dy;
      if (!cd) {
        cd = { peak: 0, peakIjk: [0, 0, 0], model: 0, voxels: 0, overlap: 0, dice: 0, ml: 0,
               lo: [Infinity, Infinity, Infinity], hi: [-1, -1, -1] };
        comps.set(root, cd);
      }
      for (let k = rs[r]; k <= re[r]; k++) {
        const i = idx[k];
        cd.voxels++;
        if (this.seg[i] & ANAT_MASK) cd.overlap++;
        if (code[k] > cd.peak) { cd.peak = code[k]; cd.peakIjk = [i % dx, y, z]; cd.model = mdl[k]; }
      }
      const xs = idx[rs[r]] % dx, xe = idx[re[r]] % dx;
      if (xs < cd.lo[0]) cd.lo[0] = xs; if (xe > cd.hi[0]) cd.hi[0] = xe;
      if (y < cd.lo[1]) cd.lo[1] = y; if (y > cd.hi[1]) cd.hi[1] = y;
      if (z < cd.lo[2]) cd.lo[2] = z; if (z > cd.hi[2]) cd.hi[2] = z;
    }
    const list: Candidate2[] = [];
    for (const cd of comps.values()) {
      cd.ml = cd.voxels * this.voxelMl;
      if (cd.ml < minMl || cd.ml > maxMl) continue;
      cd.dice = (2 * cd.overlap) / (cd.voxels + cd.overlap);
      if (cd.dice > maxDice) continue;
      list.push(cd);
    }
    list.sort((a, b) => b.peak - a.peak || b.voxels - a.voxels);
    return { list, entries: n, tooMany: false, components: comps.size };
  }

  /**
   * The annotator's explicit decision on a node the size rule flags (a large output is not
   * necessarily a false positive: a bulky conglomerate can be real). `keep` marks the component
   * containing voxel i as a confirmed true positive; `keep = false` takes that back. Saved with the
   * anatomy's nodes (so it survives reload) and undoable. The component is re-found from the seed
   * each time (largeComponents), so later edits to the node keep the decision.
   */
  setKept(bit: number, i: number, keep: boolean): NodeRecord | null {
    if (!(this.seg[i] & (1 << bit))) return null;
    const comp = this.component(bit, i);
    this.record(keep ? "keep node" : "undo keep", new Int32Array(0));
    const md = this.models[this.slotOf(bit)];
    const rec: NodeRecord = {
      id: `n${++this.nodeCounter}`, action: keep ? "keep" : "unkeep", bit, anatomy: md.anatomy, model: md.model,
      seed_ijk: this.ijkOf(i), code: null, p_lo: null, peak_code: null, ...this.stats(comp), t: Date.now(),
    };
    this.nodes.push(rec);
    this.dirty.add(bit);
    this.log(keep ? "keep" : "unkeep", { node: rec.id, bit, voxels: comp.length, seed: rec.seed_ijk });
    return rec;
  }

  /**
   * Undo a removal later (after a reload, say): the removed-false-positive component containing
   * voxel i goes back into anatomy `bit` as model output, and counts as kept (a true positive):
   * the other half of "change the decision".
   */
  restoreAt(i: number, bit: number): NodeRecord | null {
    if (!(this.seg[i] & REJ)) return null;
    this.clearSelection();
    this.showPreview(null);
    const comp = this.componentOf(REJ, i);
    this.record("restore node", comp);
    this.setBits(comp, 1 << bit, REJ | NEW);
    this.rejDirty = true;
    const md = this.models[this.slotOf(bit)];
    const rec: NodeRecord = {
      id: `n${++this.nodeCounter}`, action: "restore", bit, anatomy: md.anatomy, model: md.model,
      seed_ijk: this.ijkOf(i), code: null, p_lo: null, peak_code: null, ...this.stats(comp), t: Date.now(),
    };
    this.nodes.push(rec);
    this.dirty.add(bit);
    this.log("restore", { node: rec.id, bit, voxels: comp.length, seed: rec.seed_ijk });
    return rec;
  }

  /**
   * Every 26-connected component of every anatomy, by run-length labelling of the whole label
   * volume (one pass; empty rows are skipped a word at a time), with the annotator's keep decision.
   * Returns the components of at least `minMl`, largest first; `componentAt` then answers "which
   * large component is this voxel in" for the data probe until the next call.
   */
  largeComponents(minMl: number): LargeComp[] {
    const [dx, dy] = this.dims, rows = this.dims[1] * this.dims[2], seg = this.seg;
    const minVox = Math.max(1, Math.ceil(minMl / this.voxelMl));
    // channels 0-3: the anatomies; channel 4: removed false positives (REJ)
    const CH = [1, 2, 4, 8, REJ], NCH = CH.length, CHMASK = ANAT_MASK | REJ;
    const R = CH.map(() => ({ row: new IntBuf(), x0: new IntBuf(), x1: new IntBuf(), first: new Int32Array(rows + 1) }));
    const open = [0, 0, 0, 0, 0];
    const w32 = seg.byteOffset % 4 === 0 && dx % 4 === 0 ? new Uint32Array(seg.buffer, seg.byteOffset, seg.length >> 2) : null;
    const anyMask = CHMASK * 0x01010101;
    for (let r = 0; r < rows; r++) {
      for (let b = 0; b < NCH; b++) R[b].first[r] = R[b].row.n;
      const base = r * dx;
      if (w32) {
        let any = 0;
        for (let w = base >> 2, w1 = (base + dx) >> 2; w < w1; w++) any |= w32[w];
        if (!(any & anyMask)) continue;
      }
      // run boundaries are exactly where the channel bits change along the row
      let pv = 0;
      for (let x = 0; x <= dx; x++) {
        const v = x < dx ? seg[base + x] & CHMASK : 0;
        if (v === pv) continue;
        const ch = v ^ pv;
        for (let b = 0; b < NCH; b++) {
          if (!(ch & CH[b])) continue;
          if (v & CH[b]) open[b] = x;
          else { R[b].row.push(r); R[b].x0.push(open[b]); R[b].x1.push(x - 1); }
        }
        pv = v;
      }
    }
    for (let b = 0; b < NCH; b++) R[b].first[rows] = R[b].row.n;
    const out: LargeComp[] = [];
    const lookup: { first: Int32Array; x0: Int32Array; x1: Int32Array; comp: Int32Array }[] = [];
    for (let b = 0; b < NCH; b++) {
      const { first } = R[b], row = R[b].row.view(), x0 = R[b].x0.view(), x1 = R[b].x1.view(), n = row.length;
      const parent = new Int32Array(n);
      for (let q = 0; q < n; q++) parent[q] = q;
      const find = (a: number): number => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
      for (let q = 0; q < n; q++) {
        const r = row[q], z = (r / dy) | 0, y = r - z * dy;
        const nbr = [y > 0 ? r - 1 : -1, z > 0 && y > 0 ? r - dy - 1 : -1, z > 0 ? r - dy : -1, z > 0 && y + 1 < dy ? r - dy + 1 : -1];
        for (const nr of nbr) {
          if (nr < 0) continue;
          for (let t = first[nr], te = first[nr + 1]; t < te; t++) {
            if (x0[t] <= x1[q] + 1 && x1[t] >= x0[q] - 1) { const a = find(q), c = find(t); if (a !== c) parent[a] = c; }
          }
        }
      }
      const agg = new Map<number, { vox: number; lo: Vec3i; hi: Vec3i; rep: number; repLen: number }>();
      for (let q = 0; q < n; q++) {
        const root = find(q), r = row[q], z = (r / dy) | 0, y = r - z * dy, len = x1[q] - x0[q] + 1;
        let a = agg.get(root);
        if (!a) { a = { vox: 0, lo: [x0[q], y, z], hi: [x1[q], y, z], rep: q, repLen: 0 }; agg.set(root, a); }
        a.vox += len;
        if (x0[q] < a.lo[0]) a.lo[0] = x0[q]; if (x1[q] > a.hi[0]) a.hi[0] = x1[q];
        if (y < a.lo[1]) a.lo[1] = y; if (y > a.hi[1]) a.hi[1] = y;
        if (z < a.lo[2]) a.lo[2] = z; if (z > a.hi[2]) a.hi[2] = z;
        if (len > a.repLen) { a.rep = q; a.repLen = len; }
      }
      const compOfRoot = new Map<number, number>();
      for (const [root, a] of agg) {
        if (a.vox < minVox) continue;
        const r = row[a.rep], z = (r / dy) | 0, y = r - z * dy;
        compOfRoot.set(root, out.length);
        out.push({ bit: b < 4 ? b : -1, voxels: a.vox, ml: a.vox * this.voxelMl, lo: a.lo, hi: a.hi,
                   rep: [(x0[a.rep] + x1[a.rep]) >> 1, y, z], kept: false, removed: b === 4 });
      }
      const comp = new Int32Array(n).fill(-1);
      for (let q = 0; q < n; q++) { const c = compOfRoot.get(find(q)); if (c !== undefined) comp[q] = c; }
      lookup.push({ first, x0, x1, comp });
      const compAt = (p: Vec3i) => {
        const r = p[2] * dy + p[1];
        for (let t = first[r], te = first[r + 1]; t < te; t++) if (x0[t] <= p[0] && p[0] <= x1[t]) return comp[t];
        return -1;
      };
      if (b < 4) {
        // decisions, in order (the latest one on a component wins): keep and restore (the
        // annotator put a removed node back) say "true positive"; unkeep and delete undo that
        for (const nd of this.nodes) {
          if (nd.bit !== b || !(nd.action === "keep" || nd.action === "unkeep" || nd.action === "restore" || nd.action === "delete")) continue;
          const c = compAt(nd.seed_ijk);
          if (c >= 0) out[c].kept = nd.action === "keep" || nd.action === "restore";
        }
      } else {
        // a removed component's anatomy: from the removal's record, else the strongest model there
        for (const nd of this.nodes) {
          if (nd.action !== "delete") continue;
          const c = compAt(nd.seed_ijk);
          if (c >= 0) out[c].bit = nd.bit;
        }
        for (const o of out) {
          if (!o.removed || o.bit >= 0) continue;
          const i = this.index(...o.rep);
          let best = 0, bb = this.models[0].bit;
          for (let m = 0; m < this.models.length; m++) { const q = this.sparse[m].get(i); if (q > best) { best = q; bb = this.models[m].bit; } }
          o.bit = bb;
        }
      }
    }
    this.compLookup = lookup;
    this.compList = out;
    return [...out].sort((a, b) => b.voxels - a.voxels);
  }
  private compLookup: { first: Int32Array; x0: Int32Array; x1: Int32Array; comp: Int32Array }[] | null = null;
  private compList: LargeComp[] = [];
  /** The large component (from the last largeComponents call) of anatomy `bit` at voxel i
   *  (bit 4: the removed-false-positive component). */
  componentAt(bit: number, i: number): LargeComp | null {
    const L = this.compLookup?.[bit];
    if (!L) return null;
    const dx = this.dims[0], r = Math.floor(i / dx), x = i - r * dx;
    for (let t = L.first[r], te = L.first[r + 1]; t < te; t++) {
      if (L.x0[t] <= x && x <= L.x1[t]) return L.comp[t] >= 0 ? this.compList[L.comp[t]] : null;
      if (L.x0[t] > x) break;
    }
    return null;
  }

  /** Per-anatomy counts for the panel. */
  /** Volume per anatomy. Called after every edit, so it skips empty stretches four voxels at a
   *  time (most of a scan is empty): ~20x faster than a voxel-by-voxel pass. */
  anatomyMl(): number[] {
    const counts = [0, 0, 0, 0];
    const seg = this.seg, n = this.n;
    const count = (v: number) => { if (v & 1) counts[0]++; if (v & 2) counts[1]++; if (v & 4) counts[2]++; if (v & 8) counts[3]++; };
    let i = 0;
    if (seg.byteOffset % 4 === 0) {
      const nw = n >> 2, w32 = new Uint32Array(seg.buffer, seg.byteOffset, nw), m4 = ANAT_MASK * 0x01010101;
      for (let w = 0; w < nw; w++) {
        if (!(w32[w] & m4)) continue;
        for (let k = w << 2, e = k + 4; k < e; k++) { const v = seg[k] & ANAT_MASK; if (v) count(v); }
      }
      i = nw << 2;
    }
    for (; i < n; i++) { const v = seg[i] & ANAT_MASK; if (v) count(v); }
    return counts.map((c) => c * this.voxelMl);
  }

  /** The rejected (explicit TN) voxels as a 0/1 mask, or null when there are none. */
  rejectedMask(): { data: Uint8Array; count: number } | null {
    const data = new Uint8Array(this.n);
    let count = 0;
    for (let i = 0; i < this.n; i++) if (this.seg[i] & REJ) { data[i] = 1; count++; }
    return count ? { data, count } : null;
  }

  /** Binary mask of one anatomy (what is saved as that anatomy's .seg.nrrd body). */
  binary(bit: number): { data: Uint8Array; count: number; lo: Vec3i; hi: Vec3i } {
    const mask = 1 << bit, data = new Uint8Array(this.n);
    const lo: Vec3i = [Infinity, Infinity, Infinity], hi: Vec3i = [-1, -1, -1];
    let count = 0;
    const [dx] = this.dims;
    for (let i = 0; i < this.n; i++) {
      if (this.seg[i] & mask) {
        data[i] = 1; count++;
        const z = Math.floor(i / this.sliceVox), r = i - z * this.sliceVox, y = Math.floor(r / dx), x = r - y * dx;
        if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z;
        if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z;
      }
    }
    return { data, count, lo, hi };
  }
}

let LOGIT: Float32Array | null = null;
/** log10(p / (1 - p)) at p = p_lo(code), for every code (0 -> very negative). */
function logitTable(): Float32Array {
  if (LOGIT) return LOGIT;
  LOGIT = new Float32Array(65536);
  const S = 65534 / 8;
  LOGIT[0] = -12;
  for (let k = 1; k < 65536; k++) {
    const p = Math.min(10 ** ((k - 1) / S - 8), 1 - 1e-7);
    LOGIT[k] = Math.log10(p / (1 - p));
  }
  return LOGIT;
}

/** A large connected component of one anatomy (largeComponents). */
export interface LargeComp {
  bit: number;
  voxels: number;
  ml: number;
  lo: Vec3i;
  hi: Vec3i;
  rep: Vec3i;        // a voxel inside it (middle of its longest x-run)
  kept: boolean;     // the annotator confirmed it as a true positive
  removed: boolean;  // a removed false positive (REJ); `bit` is the anatomy it was removed from
}

/** Growable Int32 list (run tables). */
class IntBuf {
  private a = new Int32Array(1024);
  n = 0;
  push(v: number) {
    if (this.n === this.a.length) { const b = new Int32Array(this.n * 2); b.set(this.a); this.a = b; }
    this.a[this.n++] = v;
  }
  view(): Int32Array { return this.a.subarray(0, this.n); }
}

export interface Candidate2 {
  peak: number;
  peakIjk: Vec3i;
  model: number;     // model slot with the highest probability at the peak
  voxels: number;
  overlap: number;   // voxels already segmented (any anatomy)
  dice: number;
  ml: number;
  lo: Vec3i;
  hi: Vec3i;
}

export interface Candidate {
  peak: number;
  peakIjk: Vec3i;
  model: number;     // model slot
  voxels: number;
  ml: number;
  lo: Vec3i;
  hi: Vec3i;
  rim: boolean;      // touches an existing segmentation (extends a node)
}
