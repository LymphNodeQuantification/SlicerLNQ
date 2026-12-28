/**
 * The working state of one case in LNQ Annotate (v2, the per-model review): the four per-anatomy
 * ACCEPTED labels (one bit each in a Uint8 volume), the per-model probability codes, undo, and the
 * timestamped event log. The per-model cluster lists and their decisions live in review.ts.
 *
 * Bits:  0 axillary  1 mediastinal  2 abdominopelvic  3 inguinal   accepted clusters (saved, one .seg.nrrd each)
 *        4 SEL: a decided cluster taken out to be edited (its voxels stay out of the threshold's clusters)
 *        5 PREVIEW: the extent of the cluster being edited (display only)
 *        6 REJ: rejected clusters (false positives = explicit true negatives; saved as a hard-negative mask)
 *        7 CAND: the current tab's UNSET clusters at its threshold (display only, never saved or undone)
 *
 * Every anatomy starts EMPTY (2026-12-24): nothing is accepted until the annotator says so. The
 * model's own p>=0.5 output (seg0) is no longer the starting label; each model tab lists that
 * model's own connected components at that model's own threshold instead.
 *
 * LNQ-local by design; generic pieces (labelmap undo, box uploads) are candidates for SlicerLive.
 */
import { SparseCodes } from "./residual.ts";

/** A pause this long or longer between two events is not active time (as in `timing.active_s`). */
export const IDLE_MS = 60_000;

export const ANAT_MASK = 0x0f;
export const SEL = 0x10;
export const PREVIEW = 0x20;
/** Voxels of a REJECTED cluster: an explicit true negative. Excluded from every model's clusters
 *  (a rejected blob does not come back) and saved as a hard-negative mask; never in a label. */
export const REJ = 0x40;
/** The current tab's unset clusters (drawn as outlines; the 3D view shows them too). Display
 *  only: undo never restores it, the review rewrites it after every change. */
export const CAND = 0x80;
/** "Decided" voxels: accepted into some anatomy, or rejected. No model's clusters include them. */
export const DECIDED = ANAT_MASK | REJ;
const KEEP = ANAT_MASK | REJ;   // what undo restores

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

export interface EventRec { seq: number; t: number; kind: string; [k: string]: unknown }

interface UndoRec { label: string; idx: Int32Array; old: Uint8Array; onUndo?: () => void }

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
  readonly events: EventRec[] = [];
  private seq = 0;
  private undo: UndoRec[] = [];
  readonly dirty = new Set<number>();         // anatomy bits changed since last save
  /** Boxes whose labels changed since the last GPU sync. */
  readonly changedBoxes: { lo: Vec3i; hi: Vec3i }[] = [];
  pending: GrowResult | null = null;

  /** `seg` is the label volume to work in: all zero for a fresh case (nothing accepted yet). */
  constructor(readonly meta: Meta, seg: Uint8Array, sparse: SparseCodes[]) {
    this.dims = meta.grid.dims;
    this.n = this.dims[0] * this.dims[1] * this.dims[2];
    this.sliceVox = this.dims[0] * this.dims[1];
    this.seg = seg;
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
    this.events.push({ seq: ++this.seq, t: this.clock(), kind, ...data });
  }
  /** The time source of events and decisions (tests replace it). */
  clock: () => number = () => Date.now();
  /** Active milliseconds from `from` to `to`: the time between consecutive events (and the two ends),
   *  leaving out every gap of IDLE_MS or more, the rule `timing.active_s` uses for a whole save. */
  activeMs(from: number, to: number): number {
    let s = 0, after = to;
    for (let k = this.events.length - 1; k >= 0 && after > from; k--) {
      const t = this.events[k].t;
      if (t > to) continue;
      const at = Math.max(t, from);
      if (after - at < IDLE_MS) s += after - at;
      after = at;
    }
    if (after > from && after - from < IDLE_MS) s += after - from;
    return s;
  }

  /** Model slot m's strongest code within `radiusMm` of a voxel, over voxels no cluster has
   *  decided (accepted or rejected): the seed a click snaps to. */
  snapIn(m: number, c: Vec3i, radiusMm = 3): { seed: Vec3i; code: number } | null {
    const r = this.spacing.map((s) => Math.max(0, Math.ceil(radiusMm / s)));
    let best = 0, bs: Vec3i = c;
    for (let dz = -r[2]; dz <= r[2]; dz++) for (let dy = -r[1]; dy <= r[1]; dy++) for (let dx = -r[0]; dx <= r[0]; dx++) {
      const mmD = Math.hypot(dx * this.spacing[0], dy * this.spacing[1], dz * this.spacing[2]);
      if (mmD > radiusMm + 1e-6) continue;
      const x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
      if (!this.inside(x, y, z)) continue;
      const i = this.index(x, y, z);
      if (this.seg[i] & DECIDED) continue;
      const q = this.sparse[m].get(i);
      if (q > best) { best = q; bs = [x, y, z]; }
    }
    return best > 0 ? { seed: bs, code: best } : null;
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
      if (codes[li] < c) return false;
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
    const f = this.floodRuns(seed, rowRuns);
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
  boxOf(voxels: Int32Array): { lo: Vec3i; hi: Vec3i } | null {
    if (voxels.length === 0) return null;
    const dx = this.dims[0], sv = this.sliceVox;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -1, y1 = -1, z1 = -1;
    for (let k = 0; k < voxels.length; k++) {
      const i = voxels[k], z = (i / sv) | 0, r = i - z * sv, y = (r / dx) | 0, x = r - y * dx;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z;
    }
    return { lo: [x0, y0, z0], hi: [x1, y1, z1] };
  }
  markBox(voxels: Int32Array, extra?: { lo: Vec3i; hi: Vec3i } | null) {
    const b = this.boxOf(voxels);
    if (b) this.changedBoxes.push(b);
    if (extra) this.changedBoxes.push(extra);
  }
  /** Set and clear bits on a voxel list (any index type), and mark its box for the GPU. */
  setBits(voxels: Int32Array, set: number, clear: number) {
    for (let k = 0; k < voxels.length; k++) { const i = voxels[k]; this.seg[i] = (this.seg[i] & ~clear) | set; }
    this.markBox(voxels);
  }

  showPreview(g: GrowResult | null) {
    if (this.pending) this.setBits(this.pending.voxels, 0, PREVIEW);
    this.pending = g;
    if (g) this.setBits(g.voxels, PREVIEW, 0);
  }

  // ── undoable edits ───────────────────────────────────────────────────────────
  /** One undo step over `voxels`: their decided bits (anatomy + REJ) as they are now, and an
   *  optional hook that restores whatever else the step changed (the review's cluster records). */
  record(label: string, voxels: Int32Array, onUndo?: () => void) {
    if (this.stroke) {            // a stroke is ONE undo step: keep each voxel's first value
      for (let k = 0; k < voxels.length; k++) if (!this.stroke.has(voxels[k])) this.stroke.set(voxels[k], this.seg[voxels[k]] & KEEP);
      return;
    }
    const old = new Uint8Array(voxels.length);
    for (let k = 0; k < voxels.length; k++) old[k] = this.seg[voxels[k]] & KEEP;
    this.pushUndo({ label, idx: voxels, old, onUndo });
  }
  /** One undo step with the old bits given (a change whose voxels were already altered, e.g. a
   *  decided cluster lifted for editing and then decided again: undo restores the original). */
  recordWithOld(label: string, voxels: Int32Array, old: Uint8Array, onUndo?: () => void) {
    this.pushUndo({ label, idx: voxels, old: old.map((v) => v & KEEP), onUndo });
  }
  /** Undo steps dropped off the bottom of the stack (it keeps the last 200). */
  private undoDropped = 0;
  private pushUndo(u: UndoRec) {
    this.undo.push(u);
    if (this.undo.length > 200) { this.undo.shift(); this.undoDropped++; }
  }
  private stroke: Map<number, number> | null = null;
  private strokeLabel = "";
  beginStroke(label: string) { this.stroke = new Map(); this.strokeLabel = label; }
  endStroke() {
    const m = this.stroke;
    this.stroke = null;
    if (!m || !m.size) return;
    const idx = new Int32Array(m.size), old = new Uint8Array(m.size);
    let k = 0;
    for (const [i, v] of m) { idx[k] = i; old[k] = v; k++; }
    this.pushUndo({ label: this.strokeLabel, idx, old });
  }
  /** A paint/erase stroke is open (beginStroke without endStroke yet). */
  get stroking(): boolean { return this.stroke !== null; }

  /** Undo position: an edit session remembers it so Cancel can revert everything it did. It counts
   *  steps ever pushed (minus undone), so it keeps rising when the stack is full and old steps drop
   *  off; Cancel reverts while it is above the edit's mark AND a step is left to undo. */
  undoDepth(): number { return this.undoDropped + this.undo.length; }
  /** The label of the step `u` would undo (or null). */
  undoLabel(): string | null { return this.undo.length ? this.undo[this.undo.length - 1].label : null; }

  undoLast(): string | null {
    const u = this.undo.pop();
    if (!u) return null;
    this.showPreview(null);
    for (let k = 0; k < u.idx.length; k++) { const i = u.idx[k]; this.seg[i] = (this.seg[i] & ~KEEP) | u.old[k]; }
    this.markBox(u.idx);
    u.onUndo?.();
    this.log("undo", { label: u.label });
    for (const m of this.models) this.dirty.add(m.bit);
    return u.label;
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

  /** Bounding box of a voxel list. */
  bbox(voxels: Int32Array) { return this.boxOf(voxels); }

  /**
   * The clusters of model slot m at threshold code c: every 26-connected component of
   * {code_m >= c} over voxels no cluster has decided (accepted or rejected) or holds for editing
   * (SEL), with its voxels.
   * Run-length labelling straight over the model's sorted sparse entries (union-find on x-runs
   * with a dense row table), so even millions of voxels label in well under a second.
   * Components smaller than `minVox` are only counted (`hidden`); the rest come largest first,
   * each with its voxels in ascending index order.
   */
  clustersAt(m: number, c: number, minVox = 1): { list: RawCluster[]; hidden: number; entries: number; ms: number } {
    const t0 = performance.now();
    const sp = this.sparse[m], seg = this.seg, dx = this.dims[0], dy = this.dims[1], rows = this.dims[1] * this.dims[2];
    // pass 1: count the eligible entries and their x-runs
    let n = 0, R = 0, prev = -2;
    for (let k = 0; k < sp.n; k++) {
      if (sp.code[k] < c) continue;
      const i = sp.idx[k];
      if (seg[i] & (DECIDED | SEL)) continue;
      if (i !== prev + 1 || i % dx === 0) R++;
      prev = i; n++;
    }
    // pass 2: the runs, each with its strongest voxel
    const r0 = new Uint32Array(R), r1 = new Uint32Array(R), rrow = new Int32Array(R);
    const rpk = new Uint16Array(R), rpi = new Uint32Array(R);
    let r = -1; prev = -2;
    for (let k = 0; k < sp.n; k++) {
      const q = sp.code[k];
      if (q < c) continue;
      const i = sp.idx[k];
      if (seg[i] & (DECIDED | SEL)) continue;
      if (i !== prev + 1 || i % dx === 0) { r++; r0[r] = i; rrow[r] = (i / dx) | 0; rpk[r] = 0; }
      r1[r] = i;
      if (q > rpk[r]) { rpk[r] = q; rpi[r] = i; }
      prev = i;
    }
    // runs are in row order: rowStart[row] .. rowStart[row + 1]
    const rowStart = new Int32Array(rows + 1);
    for (let t = 0; t < R; t++) rowStart[rrow[t] + 1]++;
    for (let t = 0; t < rows; t++) rowStart[t + 1] += rowStart[t];
    const parent = new Int32Array(R);
    for (let t = 0; t < R; t++) parent[t] = t;
    const find = (a: number): number => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    for (let t = 0; t < R; t++) {
      const row = rrow[t], z = (row / dy) | 0, y = row - z * dy;
      const xs = r0[t] - row * dx, xe = r1[t] - row * dx;
      // the backward neighbours of a 26-connected run: (z, y-1) and (z-1, y-1..y+1)
      for (let q = 0; q < 4; q++) {
        const zz = q === 0 ? z : z - 1, yy = q === 0 ? y - 1 : y + q - 2;
        if (zz < 0 || yy < 0 || yy >= dy) continue;
        const nr = zz * dy + yy, b0 = rowStart[nr], b1 = rowStart[nr + 1];
        if (b0 === b1) continue;
        const base = nr * dx;
        let l = b0, u = b1;                       // first run ending at or after xs - 1
        while (l < u) { const mid = (l + u) >> 1; if (r1[mid] - base < xs - 1) l = mid + 1; else u = mid; }
        for (let j = l; j < b1 && r0[j] - base <= xe + 1; j++) {
          const a = find(t), bb = find(j);
          if (a !== bb) parent[a] = bb;
        }
      }
    }
    // components: sizes, then the kept ones get their stats and voxels
    const comp = new Int32Array(R).fill(-1), rootComp = new Int32Array(R).fill(-1);
    let C = 0;
    for (let t = 0; t < R; t++) { const rt = find(t); if (rootComp[rt] < 0) rootComp[rt] = C++; comp[t] = rootComp[rt]; }
    const size = new Float64Array(C);
    for (let t = 0; t < R; t++) size[comp[t]] += r1[t] - r0[t] + 1;
    const out: (RawCluster | null)[] = new Array(C).fill(null), fill = new Int32Array(C);
    let hidden = 0;
    for (let k = 0; k < C; k++) {
      if (size[k] < minVox) { hidden++; continue; }
      out[k] = { voxels: new Int32Array(size[k]), peak: 0, peakIdx: 0, lo: [Infinity, Infinity, Infinity], hi: [-1, -1, -1] };
    }
    for (let t = 0; t < R; t++) {
      const cl = out[comp[t]];
      if (!cl) continue;
      const row = rrow[t], z = (row / dy) | 0, y = row - z * dy, base = row * dx;
      const v = cl.voxels;
      let f = fill[comp[t]];
      for (let i = r0[t]; i <= r1[t]; i++) v[f++] = i;
      fill[comp[t]] = f;
      if (rpk[t] > cl.peak) { cl.peak = rpk[t]; cl.peakIdx = rpi[t]; }
      const xs = r0[t] - base, xe = r1[t] - base;
      if (xs < cl.lo[0]) cl.lo[0] = xs; if (xe > cl.hi[0]) cl.hi[0] = xe;
      if (y < cl.lo[1]) cl.lo[1] = y; if (y > cl.hi[1]) cl.hi[1] = y;
      if (z < cl.lo[2]) cl.lo[2] = z; if (z > cl.hi[2]) cl.hi[2] = z;
    }
    const list = out.filter((x): x is RawCluster => !!x).sort((a, b) => b.voxels.length - a.voxels.length || b.peak - a.peak);
    return { list, hidden, entries: n, ms: performance.now() - t0 };
  }

  /** The voxels of one brush dab at `center`: a disc of radius `radiusMm` in the plane normal to
   *  `axis` (the view it was painted in), or a ball. Voxels outside the scan are left out. */
  brushVoxels(center: Vec3i, radiusMm: number, axis: 0 | 1 | 2, sphere: boolean): Int32Array {
    const r = this.spacing.map((s) => Math.ceil(radiusMm / s));
    if (!sphere) r[axis] = 0;
    const out: number[] = [];
    for (let dz = -r[2]; dz <= r[2]; dz++) for (let dy = -r[1]; dy <= r[1]; dy++) for (let dx = -r[0]; dx <= r[0]; dx++) {
      const x = center[0] + dx, y = center[1] + dy, z = center[2] + dz;
      if (!this.inside(x, y, z)) continue;
      if (Math.hypot(dx * this.spacing[0], dy * this.spacing[1], dz * this.spacing[2]) > radiusMm) continue;
      out.push(this.index(x, y, z));
    }
    return Int32Array.from(out);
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

  /**
   * One pass over the labels for a save: per anatomy bit (0..3), and for REJ (index 4), the voxels
   * as runs [start, length, ...] in index order (a run never crosses a row), their count and box.
   * The same voxels as binary() / rejectedMask(), without a dense mask per anatomy: the bytes of the
   * .seg.nrrd are made from the runs when the save is sent (writers.ts nrrdFromRuns).
   */
  maskRuns(): MaskRuns[] {
    const masks = [1, 2, 4, 8, REJ];
    const out: MaskRuns[] = masks.map(() => ({ runs: [], count: 0, lo: [Infinity, Infinity, Infinity], hi: [-1, -1, -1] }));
    const start = new Int32Array(5).fill(-1);
    const [dx, dy, dz] = this.dims, seg = this.seg, KEEP_BITS = ANAT_MASK | REJ;
    for (let z = 0; z < dz; z++) for (let y = 0; y < dy; y++) {
      const base = (z * dy + y) * dx;
      const close = (k: number, xe: number) => {
        const o = out[k], xs = start[k], len = xe - xs + 1;
        o.runs.push(base + xs, len); o.count += len;
        if (xs < o.lo[0]) o.lo[0] = xs; if (xe > o.hi[0]) o.hi[0] = xe;
        if (y < o.lo[1]) o.lo[1] = y; if (y > o.hi[1]) o.hi[1] = y;
        if (z < o.lo[2]) o.lo[2] = z; if (z > o.hi[2]) o.hi[2] = z;
      };
      let prev = 0;
      for (let x = 0; x < dx; x++) {
        const v = seg[base + x] & KEEP_BITS;
        if (v === prev) continue;
        const ch = v ^ prev;
        for (let k = 0; k < 5; k++) if (ch & masks[k]) { if (v & masks[k]) start[k] = x; else close(k, x - 1); }
        prev = v;
      }
      if (prev) for (let k = 0; k < 5; k++) if (prev & masks[k]) close(k, dx - 1);
    }
    return out;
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
/** log10-odds of each code (p clamped below 1 - 1e-7). */
export function logitTable(): Float32Array {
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

/** A label's voxels as runs (CaseState.maskRuns). */
export interface MaskRuns { runs: number[]; count: number; lo: Vec3i; hi: Vec3i }

/** One connected component of a model's thresholded probability (CaseState.clustersAt). */
export interface RawCluster {
  voxels: Int32Array;    // global indices, ascending
  peak: number;          // the model's highest code in it
  peakIdx: number;       // where
  lo: Vec3i;
  hi: Vec3i;
}
