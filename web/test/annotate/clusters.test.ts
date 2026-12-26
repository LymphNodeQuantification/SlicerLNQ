/** The v2 per-model review on a synthetic case: clustersAt against a dense 26-connected BFS, the
 *  size floor, decisions (accept / reject / reassign / reset / lift), undo, Accept the rest, the
 *  saved form, and the cluster edit (local threshold, paint, erase). */
import { assert, assertEquals } from "jsr:@std/assert@1";
import { CaseState, CAND, DECIDED, type Meta, PREVIEW, REJ, type Vec3i } from "../../annotate/case-state.ts";
import { SparseCodes } from "../../annotate/residual.ts";
import { ClusterEdit, fromRuns, Review, toRuns } from "../../annotate/review.ts";
import { codeOf } from "../../annotate/quant.ts";

const DIMS: Vec3i = [40, 30, 20];
const N = DIMS[0] * DIMS[1] * DIMS[2];
const idx = (x: number, y: number, z: number) => (z * DIMS[1] + y) * DIMS[0] + x;

function meta(nModels: number): Meta {
  const names = ["axillary", "mediastinal", "abdominopelvic", "inguinal"];
  return {
    case_id: "SYN", worker_version: "test", quant: { id: "q", storage_floor: 1e-6, storage_floor_code: codeOf(1e-6) },
    grid: { dims: DIMS, spacing: [1, 1, 1], ijkToRAS: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], origin_lps: [0, 0, 0], direction_lps: [1, 0, 0, 0, 1, 0, 0, 0, 1] },
    ct: { url: "", size: 0, header: {} },
    models: names.slice(0, nModels).map((a, bit) => ({ bit, model: `m-${a}`, anatomy: a, snomed: "", term: a, color: [200, 100, 50] as [number, number, number], file: "", peak_code: 0, counts: {} })),
    seg0: { file: "", sha256: "" }, anatomy_ml: {}, fp_flags: [], "residual_bbox_1e-6": null, auto_points: [], contested: [],
  };
}

/** Two balls (p 0.9 at the centre, falling off), a p=0.1 bridge between them, a tiny p=0.8 speck. */
function synthetic(): Float32Array {
  const p = new Float32Array(N);
  const ball = (cx: number, cy: number, cz: number, r: number, pk: number) => {
    for (let z = 0; z < DIMS[2]; z++) for (let y = 0; y < DIMS[1]; y++) for (let x = 0; x < DIMS[0]; x++) {
      const d = Math.hypot(x - cx, y - cy, z - cz);
      if (d <= r) p[idx(x, y, z)] = Math.max(p[idx(x, y, z)], pk * (1 - 0.3 * d / r));
    }
  };
  ball(10, 15, 10, 5, 0.95);                 // A: ~515 voxels
  ball(28, 15, 10, 4, 0.9);                  // B: ~257 voxels
  for (let x = 15; x <= 24; x++) p[idx(x, 15, 10)] = Math.max(p[idx(x, 15, 10)], 0.1);   // bridge (p 0.1)
  for (let z = 2; z < 4; z++) for (let y = 2; y < 4; y++) for (let x = 2; x < 4; x++) p[idx(x, y, z)] = 0.8;   // speck: 8 voxels
  p[idx(35, 25, 15)] = 0.7; p[idx(36, 26, 16)] = 0.7;           // two voxels touching only at a corner (26-connected)
  return p;
}
function codes(p: Float32Array): Uint16Array {
  const c = new Uint16Array(N);
  for (let i = 0; i < N; i++) c[i] = p[i] >= 1e-6 ? codeOf(p[i]) : 0;
  return c;
}
function state(fields: Float32Array[]): CaseState {
  return new CaseState(meta(fields.length), new Uint8Array(N), fields.map((f) => SparseCodes.fromDense(codes(f))));
}

/** Dense reference: 26-connected components of (code >= c && not decided), sizes sorted. */
function denseSizes(st: CaseState, m: number, c: number): number[] {
  const code = new Uint16Array(N);
  for (let k = 0; k < st.sparse[m].n; k++) code[st.sparse[m].idx[k]] = st.sparse[m].code[k];
  const seen = new Uint8Array(N), sizes: number[] = [];
  for (let i0 = 0; i0 < N; i0++) {
    if (seen[i0] || code[i0] < c || (st.seg[i0] & DECIDED)) continue;
    const q = [i0]; seen[i0] = 1;
    for (let h = 0; h < q.length; h++) {
      const [x, y, z] = st.ijkOf(q[h]);
      for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy, zz = z + dz;
        if (!st.inside(xx, yy, zz)) continue;
        const j = idx(xx, yy, zz);
        if (!seen[j] && code[j] >= c && !(st.seg[j] & DECIDED)) { seen[j] = 1; q.push(j); }
      }
    }
    sizes.push(q.length);
  }
  return sizes.sort((a, b) => b - a);
}

Deno.test("clustersAt == dense 26-connected BFS on random fields (with decided voxels excluded)", () => {
  let s = 7;
  const rnd = () => { s = (s * 1103515245 + 12345) >>> 0; return (s >>> 8) / 16777216; };
  for (let trial = 0; trial < 6; trial++) {
    const p = new Float32Array(N);
    for (let i = 0; i < N; i++) { const r = rnd(); p[i] = r < 0.25 ? 10 ** (-6 * rnd()) : 0; }
    const st = state([p]);
    // some voxels decided already
    for (let i = 0; i < N; i += 97) st.seg[i] = trial % 2 ? REJ : 1;
    for (const pc of [1e-5, 1e-3, 0.1]) {
      const c = codeOf(pc);
      const r = st.clustersAt(0, c, 1);
      assertEquals(r.list.map((x) => x.voxels.length), denseSizes(st, 0, c), `trial ${trial} p ${pc}`);
      for (const cl of r.list) {
        for (let k = 1; k < cl.voxels.length; k++) assert(cl.voxels[k] > cl.voxels[k - 1], "ascending voxels");
        assertEquals(st.sparse[0].get(cl.peakIdx), cl.peak, "peak is the code at peakIdx");
      }
      const r2 = st.clustersAt(0, c, 5);
      assertEquals(r2.list.length + r2.hidden, r.list.length, "floor: listed + hidden = all");
    }
  }
});

Deno.test("threshold, floor, merge, and a decided cluster never merges", () => {
  const st = state([synthetic()]);
  const rv = new Review(st, "tester");
  rv.floorMl = 0.065;                          // 65 voxels at 1 mm
  rv.thr[0] = codeOf(0.5);
  let t = rv.unset(0);
  assertEquals(t.list.length, 2, "two balls at p 0.5");
  assertEquals(t.hidden, 2, "the speck and the corner pair are below the floor");
  rv.thr[0] = codeOf(0.05);
  t = rv.unset(0);
  assertEquals(t.list.length, 1, "the bridge joins them at p 0.05");
  const merged = t.list[0].voxels.length;
  // accept A at p 0.5, then the p 0.05 cluster is B + bridge only
  rv.thr[0] = codeOf(0.5);
  const A = rv.unset(0).list[0];
  const dA = rv.decide(A, A.voxels, "accepted", 0)!;
  assertEquals(dA.status, "accepted");
  for (const i of A.voxels) assertEquals(st.seg[i] & DECIDED, 1);
  rv.thr[0] = codeOf(0.05);
  t = rv.unset(0);
  assertEquals(t.list.length, 1);
  assertEquals(t.list[0].voxels.length, merged - A.voxels.length, "decided voxels left out");
  // undo brings A back as unset
  st.undoLast();
  assertEquals(rv.decided.length, 0);
  assertEquals(rv.unset(0).list[0].voxels.length, merged);
});

Deno.test("reject, reassign, reset, lift + re-decide, undo, Accept the rest, CAND", () => {
  const st = state([synthetic(), synthetic()]);
  const rv = new Review(st, "tester");
  const [A, B] = rv.unset(0).list;
  rv.showCand(0);
  for (const i of A.voxels) assert(st.seg[i] & CAND, "CAND on unset");
  const rB = rv.decide(B, B.voxels, "rejected", 0)!;
  for (const i of B.voxels) assertEquals(st.seg[i] & DECIDED, REJ);
  assertEquals(rv.unset(1).list.length, 1, "a rejected cluster is gone from the other model too");
  // reassign A to anatomy 1
  const aA = rv.decide(A, A.voxels, "accepted", 1)!;
  assertEquals(aA.anatomy, 1);
  assertEquals(rv.tab(0).decided.length, 2, "model 0's tab lists both (one reassigned away)");
  assertEquals(rv.tab(1).decided.length, 1, "anatomy 1's tab lists the reassigned one");
  assert(st.dirty.has(0) && st.dirty.has(1));
  // lift A, shrink it, decide again; undo restores the ORIGINAL decision exactly
  const lifted = rv.lift(aA);
  for (const i of A.voxels) assertEquals(st.seg[i] & DECIDED, 0);
  assertEquals(rv.unset(0).list.length, 0, "a cluster held for editing is not listed again meanwhile");
  const smaller = A.voxels.slice(0, 100);
  const again = rv.decide(lifted.cluster, smaller, "accepted", 0, { lifted })!;
  assertEquals(again.id, aA.id, "same cluster number");
  st.undoLast();
  for (const i of A.voxels) assertEquals(st.seg[i] & DECIDED, 2, "back in anatomy 1, every voxel");
  assertEquals(rv.decided.find((c) => c.id === aA.id)!.anatomy, 1);
  // lift then Back (unlift) changes nothing
  const l2 = rv.lift(rv.decided.find((c) => c.id === aA.id)!);
  rv.unlift(l2);
  for (const i of A.voxels) assertEquals(st.seg[i] & DECIDED, 2);
  // reset B: undecided again, then undo
  rv.reset(rv.decided.find((c) => c.id === rB.id)!);
  for (const i of B.voxels) assertEquals(st.seg[i] & DECIDED, 0);
  assertEquals(rv.unset(0).list.length, 1);
  st.undoLast();
  for (const i of B.voxels) assertEquals(st.seg[i] & DECIDED, REJ);
  // accept the rest of model 1 (nothing left: A and B are decided)
  assertEquals(rv.acceptAll(1), 0);
  st.undoLast(); st.undoLast();                         // undo A's accept and B's reject
  assertEquals(rv.decided.length, 0);
  assertEquals(rv.acceptAll(0), 2);
  assert(rv.decided.every((c) => c.bulk && c.status === "accepted"));
  st.undoLast();
  assertEquals(rv.decided.length, 0, "Accept the rest is one undo step");
});

Deno.test("saved form round-trips", () => {
  const st = state([synthetic()]);
  const rv = new Review(st, "tester");
  rv.thr[0] = codeOf(0.3);
  const [A, B] = rv.unset(0).list;
  rv.decide(A, A.voxels, "accepted", 0);
  rv.decide(B, B.voxels, "rejected", 0);
  const doc = JSON.parse(JSON.stringify(rv.serialize()));
  const st2 = state([synthetic()]);
  const rv2 = new Review(st2, "tester");
  rv2.restore(doc);
  assertEquals(st2.seg, st.seg, "bits restored exactly");
  assertEquals(rv2.thr[0], codeOf(0.3));
  assertEquals(rv2.decided.map((c) => [c.id, c.status, c.voxels.length]), rv.decided.map((c) => [c.id, c.status, c.voxels.length]));
  assertEquals(rv2.nextId, 3);
  const v = A.voxels;
  assertEquals(fromRuns(toRuns(v)), v);
});

Deno.test("cluster edit: local threshold, paint, erase, its own undo", () => {
  const st = state([synthetic()]);
  const rv = new Review(st, "tester");
  rv.thr[0] = codeOf(0.5);
  const A = rv.unset(0).list[0];
  const ed = new ClusterEdit(st, A, null);
  assertEquals(ed.voxels(), A.voxels, "starts at the cluster's extent");
  for (const i of A.voxels) assert(st.seg[i] & PREVIEW);
  assert(ed.setThreshold(codeOf(0.05)), "regrow lower");
  const low = ed.voxels().length;
  assert(low > A.voxels.length, "lower threshold = bigger (the bridge and B join)");
  ed.undo();
  assertEquals(ed.voxels(), A.voxels, "undo the threshold move");
  // paint a disc away from the ball, then erase part of it
  ed.beginStroke();
  const disc = st.brushVoxels([10, 15, 17], 2, 2, false);
  assert(ed.dab(disc, false) > 0);
  ed.endStroke();
  assert(ed.locked, "painting locks the threshold");
  assertEquals(ed.voxels().length, A.voxels.length + disc.length);
  assert(!ed.setThreshold(codeOf(0.1)), "locked");
  ed.beginStroke(); ed.dab(disc, true); ed.endStroke();
  assertEquals(ed.voxels(), A.voxels);
  ed.undo(); ed.undo();
  assert(!ed.locked && !ed.edited, "undoing every stroke unlocks it");
  // a sphere brush reaches neighbouring slices
  const ball = st.brushVoxels([20, 15, 10], 2, 2, true);
  assert(new Set([...ball].map((i) => st.ijkOf(i)[2])).size > 1, "sphere spans slices");
  ed.close();
  for (let i = 0; i < N; i++) assert(!(st.seg[i] & PREVIEW), "close clears the extent");
});

Deno.test("active time: idle gaps of a minute or more do not count", () => {
  const st = state([synthetic()]);
  let now = 1_000_000;
  st.clock = () => now;
  st.log("open");                       // t = 1 000 000
  now += 10_000; st.log("a");           // +10 s
  now += 90_000; st.log("b");           // +90 s: idle, not counted
  now += 5_000;                         // +5 s to "now", no event
  assertEquals(st.activeMs(1_000_000, now), 15_000);
  assertEquals(st.activeMs(1_005_000, now), 10_000, "from mid-gap: 5 s of the first gap, then 5 s");
  assertEquals(st.activeMs(now, now), 0);
});

Deno.test("decisions record their time, confidence, history; checks agree; all round-trip", () => {
  const st = state([synthetic(), synthetic()]);
  let now = 2_000_000;
  st.clock = () => now;
  st.log("open");
  const reader = new Review(st, "reader");
  const [A, B] = reader.unset(0).list;
  now += 12_000; st.log("open-cluster");
  now += 3_000;
  const a = reader.decide(A, A.voxels, "accepted", 0, { confidence: 2, openS: 3 })!;
  assertEquals([a.confidence, a.timeS, a.openS, a.by, a.history.length], [2, 15, 3, "reader", 0]);
  now += 4_000;
  const b = reader.decide(B, B.voxels, "rejected", 0, { confidence: 7 })!;
  assertEquals([b.confidence, b.timeS], [null, 4], "confidence outside 1..5 is not given; time since the previous decision");
  // the author changes only the confidence: one undo step
  const a2 = reader.setConfidence(a, 4)!;
  assertEquals(a2.confidence, 4);
  assertEquals(reader.setConfidence(a2, 4), null, "no change, no step");
  st.undoLast();
  assertEquals(reader.decided.find((c) => c.id === a.id)!.confidence, 2);

  // a checker: agrees with A, overrides B (rejected -> accepted as anatomy 1)
  const doc = JSON.parse(JSON.stringify(reader.serialize()));
  const st2 = state([synthetic(), synthetic()]);
  now += 600_000;
  st2.clock = () => now;
  st2.log("open");
  const expert = new Review(st2, "expert");
  expert.restore(doc);
  const ra = expert.decided.find((c) => c.id === a.id)!, rb = expert.decided.find((c) => c.id === b.id)!;
  assertEquals([ra.confidence, ra.timeS, ra.openS, ra.by], [2, 15, 3, "reader"], "restored as saved");
  now += 6_000;
  const ca = expert.check(ra, { confidence: 5, openS: 2 })!;
  assertEquals(ca.checks.map((k) => [k.by, k.confidence, k.timeS, k.openS]), [["expert", 5, 6, 2]]);
  assertEquals([ca.status, ca.by, ca.confidence], ["accepted", "reader", 2], "agreeing leaves the decision as it was");
  now += 8_000;
  const l = expert.lift(rb);
  const ob = expert.decide(l.cluster, rb.voxels, "accepted", 1, { lifted: l, confidence: 3 })!;
  assertEquals([ob.id, ob.status, ob.anatomy, ob.by, ob.confidence, ob.timeS], [b.id, "accepted", 1, "expert", 3, 8]);
  assertEquals(ob.history.map((h) => [h.status, h.anatomy, h.by, h.confidence, h.timeS]), [["rejected", 0, "reader", null, 4]],
    "the reader's decision is kept in history");
  // the order decisions were first made, whoever decided them since
  assertEquals(expert.inOrder().map((c) => c.id), [a.id, b.id]);
  // undo the override: the reader's decision is back, with no history
  st2.undoLast();
  const back = expert.decided.find((c) => c.id === b.id)!;
  assertEquals([back.status, back.by, back.history.length], ["rejected", "reader", 0]);
  st2.undoLast();
  assertEquals(expert.decided.find((c) => c.id === a.id)!.checks.length, 0, "undo takes the agreement back");

  // the whole record round-trips
  now += 1_000;
  const l2 = expert.lift(back);
  expert.decide(l2.cluster, back.voxels, "accepted", 1, { lifted: l2, confidence: 1 });
  expert.check(expert.decided.find((c) => c.id === a.id)!, { confidence: 4 });
  const doc2 = JSON.parse(JSON.stringify(expert.serialize()));
  const st3 = state([synthetic(), synthetic()]);
  const again = new Review(st3, "someone");
  again.restore(doc2);
  const strip = (cs: typeof expert.decided) => cs.map(({ voxels: _v, ...c }) => c).sort((x, y) => x.id - y.id);
  assertEquals(strip(again.decided), strip(expert.decided));
  assertEquals(st3.seg, st2.seg);
});

Deno.test("Accept the rest shares its time among its decisions", () => {
  const st = state([synthetic()]);
  let now = 3_000_000;
  st.clock = () => now;
  st.log("open");
  const rv = new Review(st, "reader");
  rv.thr[0] = codeOf(0.5);
  const n = rv.unset(0).list.length;
  now += 20_000;
  assertEquals(rv.acceptAll(0), n);
  for (const c of rv.decided) assertEquals([c.bulk, c.confidence, c.timeS], [true, null, Math.round(200 / n) / 10]);
});
