/**
 * LNQ Annotate v2: the per-model review (Steve and Tagwa, 2026-12-23/24).
 *
 * Each model has its own global probability threshold. Its CLUSTERS are the 26-connected
 * components of that model's probability at the threshold, over voxels no cluster has decided
 * yet (confluent nodes come as one cluster, by design). Every cluster at least the size floor is
 * listed, unset at first, and the annotator decides each one:
 *
 *   accepted   its voxels go into an anatomy's label: the model's own, or another one (reassign)
 *   rejected   a false positive: its voxels become an explicit true negative (REJ)
 *
 * A decision FREEZES the cluster's voxels (whatever extent it had: the global threshold's, a local
 * threshold, painted / erased). Decided voxels are left out of every model's clusters, so moving a
 * threshold later re-forms only the undecided ones and a decided cluster never merges with a new
 * one; one voxel belongs to at most one class.
 *
 * Clusters smaller than the floor (a 5 mm sphere, 0.065 mL, by default: Tagwa's 5 mm criterion)
 * are not listed and stay out of the label. An anatomy is complete when its list has no unset
 * cluster left.
 */
import { CAND, type CaseState, DECIDED, type GrowResult, PREVIEW, type RawCluster, REJ, SEL, type Vec3i } from "./case-state.ts";
import { codeOf, pLo } from "./quant.ts";

export type Status = "unset" | "accepted" | "rejected";

export interface Cluster {
  /** Case-wide number of a decided cluster (1, 2, ...); 0 while unset. */
  id: number;
  /** Stable across recomputes: unset `m<slot>:<peak voxel>`, decided `c<id>`. */
  key: string;
  /** Model slot whose probability formed it; -1 when it was painted by hand. */
  model: number;
  /** Anatomy bit: a decided cluster's class; an unset one's model's own bit. */
  anatomy: number;
  status: Status;
  /** Ascending global voxel indices (frozen once decided). */
  voxels: Int32Array;
  peak: number;
  peakIdx: number;
  lo: Vec3i;
  hi: Vec3i;
  /** Threshold code it was formed at (unset) or decided at (the edit's local threshold). */
  code: number;
  /** Decided at a threshold other than the model's global one. */
  local: boolean;
  /** Painted or erased before the decision. */
  edited: boolean;
  /** Grown or painted by the annotator, not one of the threshold's own clusters. */
  added: boolean;
  /** Decided by "Accept the rest". */
  bulk: boolean;
  decidedAt: number;
  by: string;
}

/** A decided cluster taken out of the decisions while it is edited (restored on Back). */
export interface Lifted { cluster: Cluster; old: Uint8Array; before: Cluster[] }

export const DEFAULT_FLOOR_ML = 0.065;          // a sphere 5 mm across: (pi/6) * 5^3 mm^3
export const DEFAULT_THRESHOLD_P = 0.5;

interface UnsetCache { version: number; code: number; minVox: number; list: Cluster[]; hidden: number; ms: number; entries: number }

export class Review {
  /** Per model slot: the global threshold code. */
  readonly thr: number[];
  floorMl = DEFAULT_FLOOR_ML;
  decided: Cluster[] = [];
  /** Bumps on every decision and undo: the unset lists are recomputed from it. */
  version = 0;
  nextId = 1;
  private cache: (UnsetCache | null)[];
  private cand: Int32Array[] = [];
  candModel = -1;

  constructor(readonly st: CaseState, public user: string) {
    this.thr = st.models.map(() => codeOf(DEFAULT_THRESHOLD_P));
    this.cache = st.models.map(() => null);
  }

  minVox(): number { return Math.max(1, Math.ceil(this.floorMl / this.st.voxelMl - 1e-9)); }
  ml(c: { voxels: Int32Array }): number { return c.voxels.length * this.st.voxelMl; }
  invalidate() { this.version++; }
  slotOfBit(bit: number) { return this.st.slotOf(bit); }

  /** Model slot m's unset clusters at its threshold (cached until a decision, undo or setting change). */
  unset(m: number): UnsetCache {
    const c = this.cache[m], mv = this.minVox(), code = this.thr[m];
    if (c && c.version === this.version && c.code === code && c.minVox === mv) return c;
    const r = this.st.clustersAt(m, code, mv);
    const bit = this.st.models[m].bit;
    const list = r.list.map((x) => this.fromRaw(x, m, bit, code));
    const out: UnsetCache = { version: this.version, code, minVox: mv, list, hidden: r.hidden, ms: r.ms, entries: r.entries };
    this.cache[m] = out;
    return out;
  }
  private fromRaw(x: RawCluster, m: number, bit: number, code: number): Cluster {
    return { id: 0, key: `m${m}:${x.peakIdx}`, model: m, anatomy: bit, status: "unset", voxels: x.voxels, peak: x.peak,
      peakIdx: x.peakIdx, lo: x.lo, hi: x.hi, code, local: false, edited: false, added: false, bulk: false, decidedAt: 0, by: "" };
  }

  /** What the tab of anatomy `bit` lists: its model's unset clusters, and every decided cluster
   *  of that model or in that anatomy (reassigned ones show in both). */
  tab(bit: number): { unset: Cluster[]; decided: Cluster[]; hidden: number } {
    const m = this.st.slotOf(bit);
    const u = this.unset(m);
    const decided = this.decided.filter((c) => c.anatomy === bit || c.model === m);
    return { unset: u.list, decided, hidden: u.hidden };
  }
  progress(bit: number): { decided: number; unset: number; total: number } {
    const t = this.tab(bit);
    return { decided: t.decided.length, unset: t.unset.length, total: t.decided.length + t.unset.length };
  }

  // ── the CAND display bit: the current tab's unset clusters ────────────────────
  /** Show model slot m's unset clusters (or none). Writes only the voxels that change. */
  showCand(m: number) {
    const st = this.st;
    for (const v of this.cand) st.setBits(v, 0, CAND);
    this.cand = [];
    this.candModel = m;
    if (m < 0) return;
    for (const c of this.unset(m).list) { st.setBits(c.voxels, CAND, 0); this.cand.push(c.voxels); }
  }

  // ── decisions (each one undo step) ─────────────────────────────────────────────
  /**
   * Decide a cluster: its voxels (the extent it has now) become `status`, in anatomy `bit` when
   * accepted. `lifted` is set when a decided cluster was taken out to be edited: the undo step then
   * covers its original voxels too and restores the original decision.
   */
  decide(c: Cluster, voxels: Int32Array, status: "accepted" | "rejected", bit: number,
    opts: { code?: number; edited?: boolean; added?: boolean; bulk?: boolean; lifted?: Lifted | null } = {}): Cluster | null {
    const st = this.st;
    if (!voxels.length) return null;
    const lifted = opts.lifted ?? null;
    const before = lifted ? lifted.before : [...this.decided];
    const onUndo = () => { this.decided = before; this.invalidate(); };
    if (lifted) {
      // the original voxels with their original bits, then the new extent's other voxels (each
      // voxel once: undo restores in order, so a repeat would overwrite the original)
      const lv = lifted.cluster.voxels;
      const extra = voxels.filter((i) => !has(lv, i));
      const all = concat(lv, extra);
      const old = new Uint8Array(all.length);
      old.set(lifted.old);
      for (let k = lv.length; k < all.length; k++) old[k] = st.seg[all[k]];
      st.recordWithOld(status === "accepted" ? "accept cluster" : "reject cluster", all, old, onUndo);
    } else st.record(status === "accepted" ? "accept cluster" : "reject cluster", voxels, onUndo);
    if (lifted) st.setBits(lifted.cluster.voxels, 0, SEL);
    if (status === "accepted") st.setBits(voxels, 1 << bit, DECIDED | CAND | PREVIEW | SEL);
    else st.setBits(voxels, REJ, DECIDED | CAND | PREVIEW | SEL);
    const m = c.model;
    const code = opts.code ?? c.code;
    const pk = m >= 0 ? st.peakIn(m, voxels) : { code: 0, i: voxels[0] };
    const b = st.bbox(voxels)!;
    const id = lifted ? lifted.cluster.id : this.nextId++;
    const d: Cluster = {
      id, key: `c${id}`, model: m, anatomy: status === "accepted" ? bit : (m >= 0 ? st.models[m].bit : bit), status, voxels,
      peak: pk.code, peakIdx: pk.i, lo: b.lo, hi: b.hi, code,
      local: m >= 0 && code !== this.thr[m], edited: !!opts.edited || c.edited, added: !!opts.added || c.added,
      bulk: !!opts.bulk, decidedAt: Date.now(), by: this.user,
    };
    this.decided = [...this.decided, d];
    this.markDirty(d, c, lifted?.cluster);
    this.invalidate();
    st.log("decide", { id, status, anatomy: d.anatomy, model: m >= 0 ? st.models[m].model : null, voxels: voxels.length,
      code, p: pLo(code), edited: d.edited, added: d.added, relifted: !!lifted, key: c.key });
    return d;
  }

  /** "Accept the rest": every listed unset cluster of model slot m, as its model's anatomy. One undo step. */
  acceptAll(m: number): number {
    const st = this.st;
    const list = this.unset(m).list;
    if (!list.length) return 0;
    const before = [...this.decided];
    let n = 0;
    for (const c of list) n += c.voxels.length;
    const all = new Int32Array(n);
    n = 0;
    for (const c of list) { all.set(c.voxels, n); n += c.voxels.length; }
    st.record("accept the rest", all, () => { this.decided = before; this.invalidate(); });
    const bit = st.models[m].bit;
    const add: Cluster[] = [];
    for (const c of list) {
      st.setBits(c.voxels, 1 << bit, DECIDED | CAND | PREVIEW);
      const id = this.nextId++;
      add.push({ ...c, id, key: `c${id}`, status: "accepted", anatomy: bit, bulk: true, decidedAt: Date.now(), by: this.user });
    }
    this.decided = [...this.decided, ...add];
    st.dirty.add(bit);
    this.invalidate();
    st.log("accept-rest", { model: st.models[m].model, clusters: list.length, voxels: all.length, code: this.thr[m] });
    return list.length;
  }

  /** Take a decision back: the cluster's voxels are undecided again (it re-forms at the threshold). */
  reset(c: Cluster, lifted?: Lifted | null) {
    const st = this.st;
    if (lifted) {
      st.recordWithOld("reset cluster", lifted.cluster.voxels, lifted.old, () => { this.decided = lifted.before; this.invalidate(); });
      st.setBits(lifted.cluster.voxels, 0, SEL);
    } else {
      const before = [...this.decided];
      st.record("reset cluster", c.voxels, () => { this.decided = before; this.invalidate(); });
      st.setBits(c.voxels, 0, DECIDED);
      this.decided = this.decided.filter((x) => x !== c);
    }
    this.markDirty(c);
    this.invalidate();
    st.log("reset", { id: c.id, was: c.status, anatomy: c.anatomy });
  }

  /** Take a decided cluster out of the decisions to edit it (no undo step: Back puts it back). Its
   *  voxels are held (SEL) so the threshold's clusters do not re-form over them meanwhile. */
  lift(c: Cluster): Lifted {
    const st = this.st;
    const old = new Uint8Array(c.voxels.length);
    for (let k = 0; k < c.voxels.length; k++) old[k] = st.seg[c.voxels[k]] & DECIDED;
    const before = [...this.decided];
    st.setBits(c.voxels, SEL, DECIDED);
    this.decided = this.decided.filter((x) => x !== c);
    this.invalidate();
    return { cluster: c, old, before };
  }
  unlift(l: Lifted) {
    const st = this.st, v = l.cluster.voxels;
    for (let k = 0; k < v.length; k++) st.seg[v[k]] = (st.seg[v[k]] & ~(DECIDED | SEL)) | l.old[k];
    st.markBox(v);
    this.decided = l.before;
    this.invalidate();
  }

  private markDirty(...cs: (Cluster | undefined)[]) {
    for (const c of cs) {
      if (!c) continue;
      if (c.anatomy >= 0) this.st.dirty.add(c.anatomy);
      if (c.model >= 0) this.st.dirty.add(this.st.models[c.model].bit);
    }
  }

  /** The decided cluster (or the current unset one of slot m) containing voxel i. */
  clusterAt(i: number, m: number): Cluster | null {
    const v = this.st.seg[i];
    const pool = v & DECIDED ? this.decided : v & CAND && m >= 0 ? this.unset(m).list : null;
    if (!pool) return null;
    const [x, y, z] = this.st.ijkOf(i);
    for (const c of pool) {
      if (x < c.lo[0] || x > c.hi[0] || y < c.lo[1] || y > c.hi[1] || z < c.lo[2] || z > c.hi[2]) continue;
      if (has(c.voxels, i)) return c;
    }
    return null;
  }

  // ── saving ──────────────────────────────────────────────────────────────────
  /** Every decision of the case, with each cluster's voxels as runs: [start, length, ...]. */
  serialize(): ReviewDoc {
    const st = this.st, name = (m: number) => (m >= 0 ? st.models[m].anatomy : null);
    return {
      schema: 2,
      floor_ml: this.floorMl,
      thresholds: Object.fromEntries(st.models.map((md, m) => [md.anatomy, { code: this.thr[m], p_lo: pLo(this.thr[m]) }])),
      next_id: this.nextId,
      clusters: this.decided.map((c) => ({
        id: c.id, status: c.status as "accepted" | "rejected", model: name(c.model),
        anatomy: st.models[st.slotOf(c.anatomy)].anatomy, voxels: c.voxels.length, ml: +(c.voxels.length * st.voxelMl).toFixed(4),
        peak_code: c.peak, peak_p: pLo(c.peak), peak_ijk: st.ijkOf(c.peakIdx), bbox_ijk: { lo: c.lo, hi: c.hi },
        code: c.code, p_lo: pLo(c.code), local: c.local, edited: c.edited, added: c.added, bulk: c.bulk,
        decided_at: new Date(c.decidedAt).toISOString(), by: c.by, runs: toRuns(c.voxels),
      })),
    };
  }

  /** Put the decisions of a saved review back (on a fresh state: nothing decided yet). */
  restore(doc: ReviewDoc) {
    const st = this.st;
    const slotOfName = (a: string | null) => (a == null ? -1 : st.models.findIndex((m) => m.anatomy === a));
    this.floorMl = doc.floor_ml > 0 ? doc.floor_ml : DEFAULT_FLOOR_ML;
    st.models.forEach((md, m) => { const t = doc.thresholds?.[md.anatomy]; if (t && t.code > 0) this.thr[m] = t.code; });
    const out: Cluster[] = [];
    for (const r of doc.clusters ?? []) {
      const voxels = fromRuns(r.runs);
      if (!voxels.length || voxels[voxels.length - 1] >= st.n) continue;
      const m = slotOfName(r.model), a = slotOfName(r.anatomy);
      if (a < 0) continue;
      const bit = st.models[a].bit;
      if (r.status === "accepted") st.setBits(voxels, 1 << bit, DECIDED);
      else st.setBits(voxels, REJ, DECIDED);
      const b = st.bbox(voxels)!;
      out.push({ id: r.id, key: `c${r.id}`, model: m, anatomy: bit, status: r.status, voxels, peak: r.peak_code,
        peakIdx: st.index(...r.peak_ijk), lo: b.lo, hi: b.hi, code: r.code, local: r.local, edited: r.edited,
        added: r.added, bulk: r.bulk, decidedAt: Date.parse(r.decided_at) || 0, by: r.by });
    }
    this.decided = out;
    this.nextId = Math.max(doc.next_id || 1, ...out.map((c) => c.id + 1));
    this.invalidate();
  }
}

/** A cluster being edited: its extent is the PREVIEW bit. The local threshold regrows it from its
 *  model's peak (limited only by the scan edge and by decided voxels); paint adds undecided voxels,
 *  erase takes voxels away. Painting locks the threshold (the extent is no longer a threshold's).
 *  Its own history (u) undoes strokes and threshold moves while it is open. */
export class ClusterEdit {
  readonly m: number;
  seed: Vec3i;
  peak: number;
  code: number;
  locked: boolean;
  edited = false;
  private box: { lo: Vec3i; hi: Vec3i } | null = null;
  private hist: ({ kind: "grow"; g: GrowResult | null; code: number } | { kind: "stroke"; idx: Int32Array; had: Uint8Array; locked: boolean })[] = [];
  private stroke: { idx: number[]; had: number[]; seen: Set<number> } | null = null;

  constructor(readonly st: CaseState, readonly cluster: Cluster, readonly lifted: Lifted | null) {
    this.m = cluster.model;
    this.seed = st.ijkOf(cluster.peakIdx);
    this.peak = cluster.model >= 0 ? cluster.peak : 0;
    this.code = cluster.code;
    this.locked = cluster.model < 0 || cluster.edited;
    if (cluster.voxels.length) this.showGrow(this.growOf(cluster.voxels, cluster.code));
    else st.showPreview(null);
  }
  private growOf(voxels: Int32Array, code: number): GrowResult {
    const b = this.st.bbox(voxels) ?? { lo: this.seed, hi: this.seed };
    const md = this.m >= 0 ? this.st.models[this.m] : null;
    return { bit: md?.bit ?? -1, model: md?.model ?? "", seed: this.seed, code, peak: this.peak, voxels, count: voxels.length,
      touchesEdge: false, capped: false, box: b };
  }
  private showGrow(g: GrowResult | null) {
    this.st.showPreview(g);
    this.box = g && g.count ? { lo: [...g.box.lo] as Vec3i, hi: [...g.box.hi] as Vec3i } : null;
  }
  /** The first extent of a cluster added from a click: grown at `code`, not an undo step. */
  initGrow(code: number) {
    if (this.m < 0 || this.peak <= 0) return;
    this.code = Math.min(code, this.peak);
    this.showGrow(this.st.growUnbounded(this.m, this.seed, this.code));
  }
  /** The extent at a local threshold (no-op when the threshold is locked or there is no model). */
  setThreshold(code: number): boolean {
    if (this.locked || this.m < 0 || this.peak <= 0 || code <= 0) return false;
    const c = Math.min(code, this.peak);
    if (c === this.code && this.st.pending) return false;
    this.hist.push({ kind: "grow", g: this.st.pending, code: this.code });
    const g = this.st.growUnbounded(this.m, this.seed, c);
    this.code = c;
    this.showGrow(g);
    return true;
  }
  beginStroke() { this.stroke = { idx: [], had: [], seen: new Set() }; }
  /** One brush dab: paint adds the undecided voxels of `vox` to the extent, erase removes them. */
  dab(vox: Int32Array, erase: boolean): number {
    const st = this.st, s = this.stroke;
    let n = 0;
    for (let k = 0; k < vox.length; k++) {
      const i = vox[k], v = st.seg[i];
      if (!erase && (v & DECIDED)) continue;
      const on = (v & PREVIEW) !== 0;
      if (on !== erase) continue;
      if (s && !s.seen.has(i)) { s.seen.add(i); s.idx.push(i); s.had.push(on ? 1 : 0); }
      st.seg[i] = erase ? v & ~PREVIEW : v | PREVIEW;
      n++;
    }
    if (n) {
      const b = st.bbox(vox)!;
      st.changedBoxes.push(b);
      this.box = this.box ? { lo: this.box.lo.map((x, a) => Math.min(x, b.lo[a])) as Vec3i, hi: this.box.hi.map((x, a) => Math.max(x, b.hi[a])) as Vec3i } : b;
      if (!erase && !this.cluster.voxels.length && !this.edited) this.seed = st.ijkOf(vox[0]);
      this.edited = true;
    }
    return n;
  }
  endStroke(): boolean {
    const s = this.stroke;
    this.stroke = null;
    if (!s || !s.idx.length) return false;
    this.hist.push({ kind: "stroke", idx: Int32Array.from(s.idx), had: Uint8Array.from(s.had), locked: this.locked });
    this.locked = true;                  // painted: the extent is no longer a threshold's
    return true;
  }
  /** Undo the last stroke or threshold move of this edit; false when there is none left. */
  undo(): boolean {
    const h = this.hist.pop();
    if (!h) return false;
    const st = this.st;
    if (h.kind === "grow") { this.code = h.code; this.showGrow(h.g); }
    else {
      for (let k = 0; k < h.idx.length; k++) { const i = h.idx[k]; st.seg[i] = h.had[k] ? st.seg[i] | PREVIEW : st.seg[i] & ~PREVIEW; }
      st.markBox(h.idx);
      this.locked = h.locked;
      if (!this.hist.some((x) => x.kind === "stroke")) this.edited = false;
    }
    return true;
  }
  get steps(): number { return this.hist.length; }
  /** The extent now, as ascending voxel indices. */
  voxels(): Int32Array {
    const st = this.st;
    if (!this.edited && st.pending) return Int32Array.from(st.pending.voxels).sort();
    const b = this.box;
    if (!b) return new Int32Array(0);
    const out: number[] = [], [dx, dy] = st.dims;
    for (let z = b.lo[2]; z <= b.hi[2]; z++) for (let y = b.lo[1]; y <= b.hi[1]; y++) {
      const row = (z * dy + y) * dx;
      for (let x = b.lo[0]; x <= b.hi[0]; x++) if (st.seg[row + x] & PREVIEW) out.push(row + x);
    }
    return Int32Array.from(out);
  }
  /** Clear the extent's display (the edit is over). */
  close() {
    const st = this.st, b = this.box;
    st.showPreview(null);
    if (b) {
      const [dx, dy] = st.dims;
      for (let z = b.lo[2]; z <= b.hi[2]; z++) for (let y = b.lo[1]; y <= b.hi[1]; y++) {
        const row = (z * dy + y) * dx;
        for (let x = b.lo[0]; x <= b.hi[0]; x++) st.seg[row + x] &= ~PREVIEW;
      }
      st.changedBoxes.push(b);
    }
    this.box = null;
  }
  get extentBox() { return this.box; }
}

/** A new (unset) cluster for an edit that does not start from the list: grown from a click, or
 *  painted from scratch (model -1, no voxels yet). */
export function addedCluster(st: CaseState, m: number, bit: number, seed: Vec3i, peak: number, code: number): Cluster {
  const i = st.index(...seed);
  return { id: 0, key: `added:${i}`, model: m, anatomy: bit, status: "unset", voxels: new Int32Array(0), peak, peakIdx: i,
    lo: seed, hi: seed, code, local: false, edited: false, added: true, bulk: false, decidedAt: 0, by: "" };
}

export interface ReviewDoc {
  schema: 2;
  floor_ml: number;
  thresholds: Record<string, { code: number; p_lo: number }>;
  next_id: number;
  clusters: {
    id: number; status: "accepted" | "rejected"; model: string | null; anatomy: string; voxels: number; ml: number;
    peak_code: number; peak_p: number; peak_ijk: Vec3i; bbox_ijk: { lo: Vec3i; hi: Vec3i }; code: number; p_lo: number;
    local: boolean; edited: boolean; added: boolean; bulk: boolean; decided_at: string; by: string; runs: number[];
  }[];
}

/** Ascending indices -> [start, length, start, length, ...]. */
export function toRuns(v: Int32Array): number[] {
  const out: number[] = [];
  for (let k = 0; k < v.length;) {
    let e = k;
    while (e + 1 < v.length && v[e + 1] === v[e] + 1) e++;
    out.push(v[k], e - k + 1);
    k = e + 1;
  }
  return out;
}
export function fromRuns(r: number[]): Int32Array {
  let n = 0;
  for (let k = 1; k < r.length; k += 2) n += r[k];
  const out = new Int32Array(n);
  n = 0;
  for (let k = 0; k + 1 < r.length; k += 2) for (let j = 0; j < r[k + 1]; j++) out[n++] = r[k] + j;
  return out;
}
function concat(a: Int32Array, b: Int32Array): Int32Array {
  const o = new Int32Array(a.length + b.length);
  o.set(a); o.set(b, a.length);
  return o;
}
/** Binary search in an ascending index list. */
export function has(v: Int32Array, i: number): boolean {
  let l = 0, u = v.length;
  while (l < u) { const mid = (l + u) >> 1; if (v[mid] < i) l = mid + 1; else u = mid; }
  return l < v.length && v[l] === i;
}
