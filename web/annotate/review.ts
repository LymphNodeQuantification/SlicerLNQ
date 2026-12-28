/**
 * LNQ Annotate v2: the per-model review (Steve and Tagwa, 2026-12-23/24).
 *
 * Each model has its own global probability threshold. Its CLUSTERS ("findings" in the UI) are
 * that model's BASINS cut at the threshold (annotate/basins.ts, 2026-12-27): nodes that touch only
 * below some level stay apart, split along the probability valley, so lowering a threshold only
 * adds findings or grows them. (Before, they were the 26-connected components, which merged as the
 * threshold fell.) Every cluster at least the size floor is listed, unset at first, and the
 * annotator decides each one:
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
 *
 * Every decision keeps what is needed to replay and check it (Steve, 2026-12-26): how long it took
 * (active seconds since the previous decision, and while the finding was open), an optional
 * confidence 1 (low) .. 5 (high), the decisions it replaced (history: an override never erases the
 * original), and who has checked it and agreed (checks).
 */
import { CAND, type CaseState, DECIDED, type GrowResult, PREVIEW, type RawCluster, REJ, SEL, type Vec3i } from "./case-state.ts";
import { codeOf, pLo } from "./quant.ts";
import { type Basins, buildBasins, findingsAt, groupOf, groupVoxels } from "./basins.ts";

export type Status = "unset" | "accepted" | "rejected";

/** An earlier decision on a cluster, kept when it is decided again (by its author or a checker). */
export interface Prior {
  status: "accepted" | "rejected"; anatomy: number; by: string; confidence: number | null;
  decidedAt: number; timeS: number; openS: number; voxels: number; code: number; checks: Check[];
}
/** Someone other than the author looked at a decision and agreed with it. */
export interface Check { by: string; at: number; confidence: number | null; timeS: number; openS: number }

export interface Cluster {
  /** Case-wide number of a decided cluster (1, 2, ...); 0 while unset. */
  id: number;
  /** Stable across recomputes: unset `m<slot>:<its basin's peak voxel>`, decided `c<id>`. */
  key: string;
  /** Unset: the voxel whose basin it is (the local threshold regrows that basin). */
  anchor?: number;
  /** Unset: its voxels where it touches another finding (left out of CAND, so the outlines part). */
  seam?: Int32Array;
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
  /** The author's confidence in the decision, 1 (low) .. 5 (high); null when not given. */
  confidence: number | null;
  /** Active seconds since the previous decision (a bulk decision's share of its time). */
  timeS: number;
  /** Active seconds the cluster was open in the editor before the decision (0: decided from the list). */
  openS: number;
  /** Earlier decisions on this cluster, oldest first. */
  history: Prior[];
  /** Checkers who agreed with the decision as it stands. */
  checks: Check[];
  /** The warnings shown for it when it was decided (Review.flagger): "rival:inguinal", "touches:axillary",
   *  "region:inguinal", "in:aorta". Absent in saves before 2026-12-28. */
  flags?: string[];
}

const round1 = (ms: number) => Math.round(ms / 100) / 10;
/** The fields of a new, undecided cluster. */
const UNDECIDED = { decidedAt: 0, by: "", confidence: null, timeS: 0, openS: 0, history: [] as Prior[], checks: [] as Check[] };

/** A decided cluster taken out of the decisions while it is edited (restored on Back). */
export interface Lifted { cluster: Cluster; old: Uint8Array; before: Cluster[] }

export const DEFAULT_FLOOR_ML = 0.065;          // a sphere 5 mm across: (pi/6) * 5^3 mm^3
export const DEFAULT_THRESHOLD_P = 0.5;

interface UnsetCache { version: number; code: number; minVox: number; list: Cluster[]; hidden: number; ms: number; entries: number;
  /** The model's basins are still being built (or rebuilt for a new floor): nothing is listed yet. */
  pending: boolean }

export class Review {
  /** Per model slot: the global threshold code. */
  readonly thr: number[];
  floorMl = DEFAULT_FLOOR_ML;
  decided: Cluster[] = [];
  /** Bumps on every decision and undo: the unset lists are recomputed from it. */
  version = 0;
  nextId = 1;
  private cache: (UnsetCache | null)[];
  /** Per model slot: its basins, built off the page's thread (null until they arrive). */
  private basins: (Basins | null)[];
  private waiters: (() => void)[] = [];
  private cand: Int32Array[] = [];
  candModel = -1;
  /** When this session's previous decision (or check) was made; 0 before the first. */
  lastT = 0;
  /** The warnings a cluster shows before it is decided (the page sets it); kept with the decision. */
  flagger: ((c: Cluster) => string[]) | null = null;

  constructor(readonly st: CaseState, public user: string) {
    this.thr = st.models.map(() => codeOf(DEFAULT_THRESHOLD_P));
    this.cache = st.models.map(() => null);
    this.basins = st.models.map(() => null);
  }

  // ── basins ──────────────────────────────────────────────────────────────────
  /** Model slots whose basins are missing or were built for another floor (to build now). */
  basinsNeeded(): number[] {
    const mv = this.minVox();
    return this.st.models.map((_, m) => m).filter((m) => !this.basins[m] || this.basins[m]!.floorVox !== mv);
  }
  /** A model's basins arrived (built for `floorVox`; ignored if the floor has changed since). */
  setBasins(m: number, B: Basins): boolean {
    if (B.floorVox !== this.minVox()) return false;
    this.basins[m] = B;
    this.cache[m] = null;
    if (this.ready()) { const w = this.waiters; this.waiters = []; for (const f of w) f(); }
    return true;
  }
  /** Build every needed model's basins on this thread (the tests; a browser without workers). */
  buildBasinsNow() {
    for (const m of this.basinsNeeded()) { this.st.sparse[m].rowStart ?? this.st.sparse[m].indexRows(this.st.dims);
      this.setBasins(m, buildBasins(this.st.sparse[m], this.st.dims, this.minVox())); }
  }
  basinsOf(m: number): Basins | null { const B = this.basins[m]; return B && B.floorVox === this.minVox() ? B : null; }
  ready(): boolean { return this.st.models.every((_, m) => !!this.basinsOf(m)); }
  /** Resolves when every model's basins are in (a save needs the full lists). */
  whenReady(): Promise<void> { return this.ready() ? Promise.resolve() : new Promise((r) => this.waiters.push(r)); }

  minVox(): number { return Math.max(1, Math.ceil(this.floorMl / this.st.voxelMl - 1e-9)); }
  ml(c: { voxels: Int32Array }): number { return c.voxels.length * this.st.voxelMl; }
  invalidate() { this.version++; }
  slotOfBit(bit: number) { return this.st.slotOf(bit); }

  /** Model slot m's unset clusters at its threshold (cached until a decision, undo or setting change). */
  unset(m: number): UnsetCache {
    const c = this.cache[m], mv = this.minVox(), code = this.thr[m];
    if (c && c.version === this.version && c.code === code && c.minVox === mv) return c;
    const B = this.basinsOf(m);
    if (!B) return { version: this.version, code, minVox: mv, list: [], hidden: 0, ms: 0, entries: 0, pending: true };
    const st = this.st;
    const r = findingsAt(B, st.sparse[m], st.seg, st.dims, code, mv);
    const bit = st.models[m].bit;
    const list = r.list.map((x) => this.fromRaw(x, m, bit, code, B.peakIdx[x.root], x.seam));
    const out: UnsetCache = { version: this.version, code, minVox: mv, list, hidden: r.hidden, ms: r.ms, entries: r.entries, pending: false };
    this.cache[m] = out;
    return out;
  }
  private fromRaw(x: RawCluster, m: number, bit: number, code: number, anchor: number, seam: Int32Array): Cluster {
    return { id: 0, key: `m${m}:${anchor}`, anchor, seam, model: m, anatomy: bit, status: "unset", voxels: x.voxels, peak: x.peak,
      peakIdx: x.peakIdx, lo: x.lo, hi: x.hi, code, local: false, edited: false, added: false, bulk: false, ...UNDECIDED,
      history: [], checks: [] };
  }

  /** The extent of cluster c at a local threshold, inside its own basin (so it never runs into a
   *  neighbour); null when it has no model, or its basins are not in yet (the editor then grows
   *  by connectivity, as before). */
  grower(c: Cluster): Grower | null {
    const m = c.model;
    const B = m >= 0 ? this.basinsOf(m) : null;
    if (!B) return null;
    const st = this.st, md = st.models[m], sp = st.sparse[m];
    const anchor = c.anchor ?? c.peakIdx, seed = st.ijkOf(anchor);
    return (code: number): GrowResult => {
      const g = groupOf(B, sp, anchor, code);
      if (g < 0) return st.growUnbounded(m, seed, code);
      const r = groupVoxels(B, sp, st.seg, st.dims, g, code);
      return { bit: md.bit, model: md.model, seed, code, peak: r.peak, voxels: r.voxels, count: r.voxels.length,
        touchesEdge: false, capped: false, box: r.voxels.length ? { lo: r.lo, hi: r.hi } : { lo: seed, hi: seed } };
    };
  }
  /** The listed unset finding of slot m whose basin voxel i is in at code c (a click below the
   *  threshold on a listed finding's rim), or null. */
  unsetBasinAt(m: number, i: number, c: number): Cluster | null {
    const B = this.basinsOf(m);
    if (!B) return null;
    const g = groupOf(B, this.st.sparse[m], i, c);
    if (g < 0) return null;
    const key = `m${m}:${B.peakIdx[g]}`;
    return this.unset(m).list.find((x) => x.key === key) ?? null;
  }

  /** What the tab of anatomy `bit` lists: its model's unset clusters, and every decided cluster
   *  of that model or in that anatomy (reassigned ones show in both). */
  tab(bit: number): { unset: Cluster[]; decided: Cluster[]; hidden: number; pending: boolean } {
    const m = this.st.slotOf(bit);
    const u = this.unset(m);
    const decided = this.decided.filter((c) => c.anatomy === bit || c.model === m);
    return { unset: u.list, decided, hidden: u.hidden, pending: u.pending };
  }
  /** `pending`: the model's findings are not listed yet, so `unset` is not known (0 meanwhile). */
  progress(bit: number): { decided: number; unset: number; total: number; pending: boolean } {
    const t = this.tab(bit);
    return { decided: t.decided.length, unset: t.unset.length, total: t.decided.length + t.unset.length, pending: t.pending };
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
    // where two findings touch, one of them leaves its seam out, so each draws its own outline
    for (const c of this.unset(m).list) if (c.seam?.length) st.setBits(c.seam, 0, CAND);
  }

  /** Active ms since this session's previous decision or check (or since the session began), and
   *  the time now, which becomes the previous decision's time. */
  private took(): { ms: number; now: number } {
    const now = this.st.clock();
    const from = this.lastT || (this.st.events[0]?.t ?? now);
    this.lastT = now;
    return { ms: this.st.activeMs(from, now), now };
  }
  /** Every decision, in the order first made (a re-decided cluster keeps its first decision's place).
   *  `open`: a decided cluster lifted out for editing, listed in its place meanwhile. */
  inOrder(open?: Cluster | null): Cluster[] {
    const first = (c: Cluster) => c.history.length ? c.history[0].decidedAt : c.decidedAt;
    const all = open && !this.decided.includes(open) ? [...this.decided, open] : [...this.decided];
    return all.sort((a, b) => first(a) - first(b) || a.id - b.id);
  }

  // ── decisions (each one undo step) ─────────────────────────────────────────────
  /**
   * Decide a cluster: its voxels (the extent it has now) become `status`, in anatomy `bit` when
   * accepted. `lifted` is set when a decided cluster was taken out to be edited: the undo step then
   * covers its original voxels too and restores the original decision.
   */
  decide(c: Cluster, voxels: Int32Array, status: "accepted" | "rejected", bit: number,
    opts: { code?: number; edited?: boolean; added?: boolean; bulk?: boolean; lifted?: Lifted | null;
      confidence?: number | null; openS?: number } = {}): Cluster | null {
    const st = this.st;
    if (!voxels.length) return null;
    const shown = this.flagger ? this.flagger(c) : [];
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
      st.recordWithOld(status === "accepted" ? "accept finding" : "reject finding", all, old, onUndo);
    } else st.record(status === "accepted" ? "accept finding" : "reject finding", voxels, onUndo);
    if (lifted) st.setBits(lifted.cluster.voxels, 0, SEL);
    if (status === "accepted") st.setBits(voxels, 1 << bit, DECIDED | CAND | PREVIEW | SEL);
    else st.setBits(voxels, REJ, DECIDED | CAND | PREVIEW | SEL);
    const m = c.model;
    const code = opts.code ?? c.code;
    const pk = m >= 0 ? st.peakIn(m, voxels) : { code: 0, i: voxels[0] };
    const b = st.bbox(voxels)!;
    const id = lifted ? lifted.cluster.id : this.nextId++;
    const t = this.took();
    const was = lifted?.cluster;
    const d: Cluster = {
      id, key: `c${id}`, model: m, anatomy: status === "accepted" ? bit : (m >= 0 ? st.models[m].bit : bit), status, voxels,
      peak: pk.code, peakIdx: pk.i, lo: b.lo, hi: b.hi, code,
      local: m >= 0 && code !== this.thr[m], edited: !!opts.edited || c.edited, added: !!opts.added || c.added,
      bulk: !!opts.bulk, decidedAt: t.now, by: this.user,
      confidence: validConfidence(opts.confidence), timeS: round1(t.ms), openS: opts.openS ?? 0,
      history: was ? [...was.history, priorOf(was)] : [], checks: [], flags: shown,
    };
    this.decided = [...this.decided, d];
    this.markDirty(d, c, lifted?.cluster);
    this.invalidate();
    st.log("decide", { id, status, anatomy: d.anatomy, model: m >= 0 ? st.models[m].model : null, voxels: voxels.length,
      code, p: pLo(code), edited: d.edited, added: d.added, relifted: !!lifted, key: c.key,
      confidence: d.confidence, time_s: d.timeS, open_s: d.openS,
      ...(was ? { replaced: { status: was.status, anatomy: was.anatomy, by: was.by, confidence: was.confidence } } : {}) });
    return d;
  }

  /** "Accept the rest": every listed unset cluster of model slot m, as its model's anatomy. One undo step. */
  acceptAll(m: number): number {
    const st = this.st;
    const list = this.unset(m).list;
    if (!list.length) return 0;
    const shown = list.map((c) => (this.flagger ? this.flagger(c) : []));
    const before = [...this.decided];
    let n = 0;
    for (const c of list) n += c.voxels.length;
    const all = new Int32Array(n);
    n = 0;
    for (const c of list) { all.set(c.voxels, n); n += c.voxels.length; }
    st.record("accept the rest", all, () => { this.decided = before; this.invalidate(); });
    const bit = st.models[m].bit;
    const add: Cluster[] = [];
    const t = this.took(), share = round1(t.ms / list.length);
    list.forEach((c, k) => {
      st.setBits(c.voxels, 1 << bit, DECIDED | CAND | PREVIEW);
      const id = this.nextId++;
      add.push({ ...c, id, key: `c${id}`, status: "accepted", anatomy: bit, bulk: true, decidedAt: t.now, by: this.user,
        confidence: null, timeS: share, openS: 0, history: [], checks: [], flags: shown[k] });
    });
    this.decided = [...this.decided, ...add];
    st.dirty.add(bit);
    this.invalidate();
    st.log("accept-rest", { model: st.models[m].model, clusters: list.length, voxels: all.length, code: this.thr[m],
      time_s: round1(t.ms) });
    return list.length;
  }

  /** Agree with someone else's decision, as it stands (its voxels and class unchanged). One undo step. */
  check(c: Cluster, opts: { confidence?: number | null; openS?: number } = {}): Cluster | null {
    const st = this.st;
    const k = this.decided.indexOf(c);
    if (k < 0) return null;
    const before = [...this.decided];
    st.record("agree", new Int32Array(0), () => { this.decided = before; this.invalidate(); });
    const t = this.took();
    const ck: Check = { by: this.user, at: t.now, confidence: validConfidence(opts.confidence), timeS: round1(t.ms), openS: opts.openS ?? 0 };
    const d: Cluster = { ...c, checks: [...c.checks.filter((x) => x.by !== this.user), ck] };
    this.decided = this.decided.map((x) => (x === c ? d : x));
    this.markDirty(d);
    this.invalidate();
    st.log("agree", { id: c.id, status: c.status, anatomy: c.anatomy, author: c.by, author_confidence: c.confidence,
      confidence: ck.confidence, time_s: ck.timeS, open_s: ck.openS });
    return d;
  }
  /** The author changes the confidence of their own decision, nothing else. One undo step. */
  setConfidence(c: Cluster, confidence: number | null): Cluster | null {
    const st = this.st, v = validConfidence(confidence);
    const k = this.decided.indexOf(c);
    if (k < 0 || c.confidence === v) return null;
    const before = [...this.decided];
    st.record("confidence", new Int32Array(0), () => { this.decided = before; this.invalidate(); });
    const d: Cluster = { ...c, confidence: v };
    this.decided = this.decided.map((x) => (x === c ? d : x));
    this.markDirty(d);
    this.invalidate();
    st.log("confidence", { id: c.id, was: c.confidence, confidence: v });
    return d;
  }

  /** Take a decision back: the cluster's voxels are undecided again (it re-forms at the threshold). */
  reset(c: Cluster, lifted?: Lifted | null) {
    const st = this.st;
    if (lifted) {
      st.recordWithOld("reset finding", lifted.cluster.voxels, lifted.old, () => { this.decided = lifted.before; this.invalidate(); });
      st.setBits(lifted.cluster.voxels, 0, SEL);
    } else {
      const before = [...this.decided];
      st.record("reset finding", c.voxels, () => { this.decided = before; this.invalidate(); });
      st.setBits(c.voxels, 0, DECIDED);
      this.decided = this.decided.filter((x) => x !== c);
    }
    this.markDirty(c);
    this.invalidate();
    st.log("reset", { id: c.id, was: c.status, anatomy: c.anatomy, by: c.by, confidence: c.confidence });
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
    // (an unset finding's seam voxels are not CAND: look in the list for any undecided voxel)
    const pool = v & DECIDED ? this.decided : m >= 0 ? this.unset(m).list : null;
    if (!pool) return null;
    const [x, y, z] = this.st.ijkOf(i);
    for (const c of pool) {
      if (x < c.lo[0] || x > c.hi[0] || y < c.lo[1] || y > c.hi[1] || z < c.lo[2] || z > c.hi[2]) continue;
      if (has(c.voxels, i)) return c;
    }
    return null;
  }

  // ── another class's claim (Steve, 2026-12-28) ──────────────────────────────────
  // A tab draws only its own class, so a node whose other half was accepted as another class (or
  // rejected from another model's list) looked unfinished: MED_LYMPH_006's inguinal node, half of it
  // accepted as axillary in step 2 because the axillary model fires in the groin too.

  /** Decided clusters next to `voxels` (ascending) that another class holds: accepted as an anatomy
   *  other than `bit`, or rejected from a model other than slot `m`. Largest first. */
  touching(voxels: Int32Array, bit: number, m: number): Cluster[] {
    const st = this.st, [dx, dy, dz] = st.dims, sxy = dx * dy;
    const out: Cluster[] = [], seen: Cluster[] = [];
    const look = (j: number) => {
      if (!(st.seg[j] & DECIDED) || has(voxels, j)) return;
      for (const c of seen) if (has(c.voxels, j)) return;
      const c = this.clusterAt(j, -1);
      if (!c) return;
      seen.push(c);
      if (c.status === "accepted" ? c.anatomy !== bit : c.model !== m) out.push(c);
    };
    for (let k = 0; k < voxels.length; k++) {
      const i = voxels[k], x = i % dx, y = Math.floor(i / dx) % dy, z = Math.floor(i / sxy);
      if (x > 0) look(i - 1);
      if (x < dx - 1) look(i + 1);
      if (y > 0) look(i - dx);
      if (y < dy - 1) look(i + dx);
      if (z > 0) look(i - sxy);
      if (z < dz - 1) look(i + sxy);
    }
    return out.sort((a, b) => b.voxels.length - a.voxels.length);
  }

  private rivalCache = new Map<string, { slot: number; code: number; own: number }[]>();
  /** Other models at least as sure as this cluster's class model over its voxels (and at p >= 0.5):
   *  a hint that the class is wrong. Rejected clusters have none. Strongest first. */
  rivals(c: Cluster): { slot: number; code: number; own: number }[] {
    if (c.status === "rejected" || !c.voxels.length) return [];
    const st = this.st, cls = st.slotOf(c.anatomy);
    const key = `${c.key}:${c.anatomy}:${c.voxels.length}:${c.voxels[0]}`;
    const hit = this.rivalCache.get(key);
    if (hit) return hit;
    const own = c.status === "unset" && c.model === cls ? c.peak : st.peakIn(cls, c.voxels).code;
    const floor = Math.max(own, codeOf(0.5));
    const out: { slot: number; code: number; own: number }[] = [];
    st.models.forEach((_, s) => {
      if (s === cls) return;
      const p = st.peakIn(s, c.voxels).code;
      if (p >= floor) out.push({ slot: s, code: p, own });
    });
    out.sort((a, b) => b.code - a.code);
    if (this.rivalCache.size > 5000) this.rivalCache.clear();
    this.rivalCache.set(key, out);
    return out;
  }

  // ── saving ──────────────────────────────────────────────────────────────────
  /** Every decision of the case, with each cluster's voxels as runs: [start, length, ...]. */
  serialize(): ReviewDoc {
    const st = this.st, name = (m: number) => (m >= 0 ? st.models[m].anatomy : null);
    const anat = (bit: number) => st.models[st.slotOf(bit)].anatomy;
    const iso = (t: number) => new Date(t).toISOString();
    const check = (k: Check) => ({ by: k.by, at: iso(k.at), confidence: k.confidence, time_s: k.timeS, open_s: k.openS });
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
        decided_at: iso(c.decidedAt), by: c.by, confidence: c.confidence, time_s: c.timeS, open_s: c.openS,
        history: c.history.map((h) => ({ status: h.status, anatomy: anat(h.anatomy), by: h.by, confidence: h.confidence,
          decided_at: iso(h.decidedAt), time_s: h.timeS, open_s: h.openS, voxels: h.voxels, code: h.code, checks: h.checks.map(check) })),
        checks: c.checks.map(check),
        flags: c.flags ?? [],
        runs: toRuns(c.voxels),
      })),
    };
  }

  /** Put the decisions of a saved review back (on a fresh state: nothing decided yet). */
  restore(doc: ReviewDoc) {
    const st = this.st;
    const slotOfName = (a: string | null) => (a == null ? -1 : st.models.findIndex((m) => m.anatomy === a));
    const bitOfName = (a: string) => { const s = slotOfName(a); return s >= 0 ? st.models[s].bit : -1; };
    const check = (k: SavedCheck): Check => ({ by: String(k.by ?? ""), at: Date.parse(k.at) || 0, confidence: validConfidence(k.confidence),
      timeS: +k.time_s || 0, openS: +k.open_s || 0 });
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
        added: r.added, bulk: r.bulk, decidedAt: Date.parse(r.decided_at) || 0, by: r.by,
        // saves before 2026-12-26 have no timing, confidence, history or checks
        confidence: validConfidence(r.confidence), timeS: +(r.time_s ?? 0) || 0, openS: +(r.open_s ?? 0) || 0,
        history: (r.history ?? []).map((h) => ({ status: h.status, anatomy: bitOfName(h.anatomy), by: String(h.by ?? ""),
          confidence: validConfidence(h.confidence), decidedAt: Date.parse(h.decided_at) || 0, timeS: +h.time_s || 0,
          openS: +h.open_s || 0, voxels: +h.voxels || 0, code: +h.code || 0, checks: (h.checks ?? []).map(check) })),
        checks: (r.checks ?? []).map(check), flags: Array.isArray(r.flags) ? r.flags.map(String) : [] });
    }
    this.decided = out;
    this.nextId = Math.max(doc.next_id || 1, ...out.map((c) => c.id + 1));
    this.invalidate();
  }
}

/** The extent of a cluster at a code (Review.grower). */
export type Grower = (code: number) => GrowResult;

/** A cluster being edited: its extent is the PREVIEW bit. The local threshold regrows it inside its
 *  own basin (Review.grower; without basins, from its model's peak, limited only by the scan edge
 *  and by decided voxels); paint adds undecided voxels,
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

  constructor(readonly st: CaseState, readonly cluster: Cluster, readonly lifted: Lifted | null,
    private readonly grower: Grower | null = null) {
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
    this.showGrow(this.grow(this.code));
  }
  /** The extent at a local threshold (no-op when the threshold is locked or there is no model). */
  setThreshold(code: number): boolean {
    if (this.locked || this.m < 0 || this.peak <= 0 || code <= 0) return false;
    const c = Math.min(code, this.peak);
    if (c === this.code && this.st.pending) return false;
    this.hist.push({ kind: "grow", g: this.st.pending, code: this.code });
    const g = this.grow(c);
    this.code = c;
    this.showGrow(g);
    return true;
  }
  private grow(c: number): GrowResult { return this.grower ? this.grower(c) : this.st.growUnbounded(this.m, this.seed, c); }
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
    lo: seed, hi: seed, code, local: false, edited: false, added: true, bulk: false, ...UNDECIDED, history: [], checks: [] };
}

/** 1..5, or null for anything else (not given). */
export function validConfidence(v: unknown): number | null {
  const n = typeof v === "number" ? v : NaN;
  return Number.isInteger(n) && n >= 1 && n <= 5 ? n : null;
}
function priorOf(c: Cluster): Prior {
  return { status: c.status as "accepted" | "rejected", anatomy: c.anatomy, by: c.by, confidence: c.confidence, decidedAt: c.decidedAt,
    timeS: c.timeS, openS: c.openS, voxels: c.voxels.length, code: c.code, checks: c.checks };
}

interface SavedCheck { by: string; at: string; confidence: number | null; time_s: number; open_s: number }

export interface ReviewDoc {
  schema: 2;
  floor_ml: number;
  thresholds: Record<string, { code: number; p_lo: number }>;
  next_id: number;
  clusters: {
    id: number; status: "accepted" | "rejected"; model: string | null; anatomy: string; voxels: number; ml: number;
    peak_code: number; peak_p: number; peak_ijk: Vec3i; bbox_ijk: { lo: Vec3i; hi: Vec3i }; code: number; p_lo: number;
    local: boolean; edited: boolean; added: boolean; bulk: boolean; decided_at: string; by: string; runs: number[];
    /** Since 2026-12-26 (absent in older saves). */
    confidence?: number | null; time_s?: number; open_s?: number;
    history?: { status: "accepted" | "rejected"; anatomy: string; by: string; confidence: number | null; decided_at: string;
      time_s: number; open_s: number; voxels: number; code: number; checks: SavedCheck[] }[];
    checks?: SavedCheck[];
    /** Since 2026-12-28: the warnings shown when it was decided. */
    flags?: string[];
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
