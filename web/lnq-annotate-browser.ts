/**
 * LNQ Annotate v2: a guided review of the four LNQ models' outputs, one model at a time
 * (Steve and Tagwa, 2026-12-23/24; see web/annotate/review.ts for the model of a decision).
 *
 *   1. CT       read the scan with no overlays at all.
 *   2. a tab per model (axillary, mediastinal, abdominopelvic, inguinal): the model's own
 *      threshold; its clusters (connected regions above it, confluent nodes as one) outlined in
 *      the slices and shown in 3D over the bones while the threshold is dragged; one list with
 *      every cluster's volume and decision. Open one (list, a click in a view or in 3D, n / p):
 *      its local threshold and paint / erase set its extent, then Accept, Reject (a false
 *      positive) or accept as another class (its buttons). Keys 1-5 accept the open finding with
 *      that confidence and go on to the next. Nothing is in the label until accepted.
 *   3. Finish   every anatomy with nothing unset can be marked complete.
 *   The six steps (CT, the four models, Finish) are numbered in the side panel, with Next under
 *   them. A mosaic (Ax / Sag / Cor beside the global threshold) shows every listed finding side by
 *   side while the threshold is dragged (Steve, 2026-12-27).
 *
 * Kept from v1: the three linked slice views, marching ants, shift+move jump, double-click
 * maximize, rulers, Esc one level at a time, worker case preparation + next-case prefetch, and
 * the Chronicle save (one Annotation per anatomy). URL: lnq-annotate.html?case=MED_LYMPH_087
 */
import { initDevice } from "@slicerlive/render/device.ts";
import { SliceRenderer, type Orientation } from "@slicerlive/render/slice-renderer.ts";
import { SliceInteractor } from "@slicerlive/render/slice-interactor.ts";
import { attachSliceControls } from "@slicerlive/render/demos/slice-control.ts";
import { drawCross } from "@slicerlive/render/demos/crosshair.ts";
import { patientToTextureFromIjkToRAS, volumeAABBFromIjkToRAS, type Vec3 } from "@slicerlive/render/mat4.ts";
import { CT_PRESETS } from "./lnq-review-scene.ts";
import { ANAT_MASK, CAND, CaseState, DECIDED, type Meta, PREVIEW, REJ, type Vec3i } from "./annotate/case-state.ts";
import { createCtTextureFromHalf, LabelTexture, takeChangedBox } from "./annotate/gpu-volumes.ts";
import { halfToFloat } from "./annotate/half.ts";
import { openCase, type PrefetchState, prefetchCase, pruneCache } from "./annotate/prep-client.ts";
import { codeOf, codeToSlider, fmtP, pLo, SCALE, sliderToCode } from "./annotate/quant.ts";
import { markupsJson, rejectedHeader, segHeader } from "./annotate/writers.ts";
import { type AnnotateConfig, applyReader, getDoc, headAnnotation, keepQuery } from "./annotate/chronicle.ts";
import { authFetch, authStats, whoAmI } from "./annotate/auth.ts";
import { maskLoops } from "./annotate/contour.ts";
import { addedCluster, type Cluster, ClusterEdit, type Lifted, Review, type ReviewDoc, validConfidence } from "./annotate/review.ts";
import { type Basins, buildBasins, SPLIT_H } from "./annotate/basins.ts";
import { allJobs, drain, type DrainEvent, type JobAnatomy, type JobBlob, localCopy, outboxAvailable, putJob, type SaveJob, unsent, uploadJob } from "./annotate/outbox.ts";
import { View3D } from "./annotate/view3d.ts";
import { type AnatFlag, type Anatomy, anatomyAt, anatomyColors, anatomyFlags, loadAnatomy } from "./annotate/anatomy.ts";

const APP_VERSION = "2.0.0";
const ORIENTS: Orientation[] = ["axial", "coronal", "sagittal"];
const NORMAL_AXIS: Record<Orientation, 0 | 1 | 2> = { sagittal: 0, coronal: 1, axial: 2 };
const TICKS = 1000;
/** The sliders' low end: the payload's storage floor (1e-6 today; nothing is stored below it). */
let SLIDER_LO_P = 1e-6;
const LARGE_ML = 50;                  // a cluster this big gets a badge (it may be real: a bulky conglomerate)
/** Left-drag scrolling, in mm of tissue per CSS pixel: the same hand movement crosses the same
 *  anatomy in every view and every scan, whatever its slice spacing or field of view (about twice
 *  the old 7 px per slice on a typical 1 mm scan; Steve, 2026-12-27). */
const SCROLL_MM_PER_PX = 0.3;
const $ = (id: string) => document.getElementById(id)!;
const status = (m: string, err = false) => { const e = $("status"); e.textContent = m; e.style.color = err ? "#ff6b74" : "#9fb3d0"; };
let toastTimer = 0;
const toast = (m: string) => {
  const t = $("toast"); t.textContent = m; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 2800);
};
const hex = (c: number[]) => "#" + c.map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, "0")).join("");
const brighter = (c: number[]) => c.map((v) => v + (255 - v) * 0.55);
const fmtMl = (v: number) => v < 0.1 ? v.toFixed(3) : v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : Math.round(v).toString();
const short = (a: string) => a === "abdominopelvic" ? "abd/pelvic" : a;

/** A ruler: a line measured on one slice (both ends on the plane it was drawn in), with an
 *  optional name. Saved with the case (every save writes the whole list; the newest head wins). */
interface Ruler {
  n: number;
  name: string;
  p1: Vec3;
  p2: Vec3;
  plane: Orientation;
  created_at: string;
  created_by: string;
}

/** The cluster being edited. */
interface Edit {
  ce: ClusterEdit;
  c: Cluster;
  lifted: Lifted | null;
  /** The class it is accepted as by Accept (its model's, or what it already had). */
  bit: number;
  ras: Vec3;
  /** When it was opened (the clock of the case's events): how long it was open before the decision. */
  openedT: number;
  /** The confidence (1 low .. 5 high) the next decision on it will carry; null: not given. */
  conf: number | null;
}

type Tab = "ct" | "decisions" | "finish" | number;     // a number: the anatomy bit of a model tab

/** Text for innerHTML: names in a saved decisions file are not trusted markup. */
const escHtml = (v: unknown) => String(v ?? "").replace(/[&<>"']/g, (ch) => `&#${ch.charCodeAt(0)};`);
/** Seconds as "8 s" / "2m 05s". */
const fmtS = (s: number) => s < 60 ? `${s < 10 ? s.toFixed(1) : Math.round(s)} s` : `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`;

/** Header: who is signed in (and a sign-out link in production); view-only notice. */
function showWho(me: { user: string; name: string; email?: string; devServer: boolean }, canWrite: boolean) {
  const w = $("who");
  w.textContent = "";
  const n = document.createElement("span");
  n.textContent = me.devServer ? `dev user ${me.user}` : `${me.name}`;
  n.title = me.email ?? me.user;
  w.appendChild(n);
  if (!canWrite) {
    const v = document.createElement("b"); v.textContent = " · view only"; v.style.color = "#ffcc33"; w.appendChild(v);
    for (const id of ["save", "save-next"]) ($(id) as HTMLButtonElement).disabled = true;
    $("save-state").textContent = "view only — changes are not saved";
  }
  if (!me.devServer) {
    const a = document.createElement("a"); a.href = `/auth/logout?next=${encodeURIComponent("/auth/")}`; a.textContent = "sign out";
    w.append(" · ", a);
  }
}

async function main() {
  // where a case's load time goes (shown in the console, and logged with the case's events)
  const loadTiming: Record<string, number> = {};
  let tMark = performance.now();
  const mark = (k: string) => { const now = performance.now(); loadTiming[k] = Math.round(now - tMark); tMark = now; };
  const q = new URLSearchParams(location.search);
  // started together: the config, who is signed in, and the GPU (each a round trip or more)
  const cfgP = authFetch("config.json", { cache: "no-store" }).then((r) => r.json() as Promise<AnnotateConfig>);
  const meP = whoAmI();
  const gpuP = "gpu" in navigator ? initDevice() : null;
  gpuP?.catch(() => {});                       // awaited below; a failure is reported there
  const cfg = await cfgP;
  const metaP = authFetch(`${cfg.payloadBase}/${q.get("case") ?? cfg.cases[0]}/meta.json`, { cache: "no-store" }).then((r) => r.json() as Promise<Meta>);
  metaP.catch(() => {});
  // who saves is the signed-in user (production: lnq-auth; dev server: its fixed dev user)
  const me = await meP;
  cfg.user = me.user;
  // a reader with projects of their own saves there (?round=main: the main round, view only)
  const canWrite = applyReader(cfg, me.user, me.canWrite, q);
  // the round / check mode (?round=main, ?review=<reader>) carries over to the links
  const round = keepQuery(q);
  const caseId = q.get("case") ?? cfg.cases[0];
  const base = `${cfg.payloadBase}/${caseId}`;
  if (cfg.dev) { $("dev").style.display = "inline"; $("dev").textContent = `DEV · ${cfg.db}`; }
  if (cfg.study) { $("study").style.display = "inline"; $("study").textContent = cfg.study; }
  if (round) ($("to-worklist") as HTMLAnchorElement).href = `./lnq-annotate-worklist.html?${round.slice(1)}`;
  showWho(me, canWrite);
  $("case-label").textContent = caseId;
  document.title = `LNQ Annotate · ${caseId}`;
  if (!gpuP) { status("WebGPU not available — needs Chrome/Edge 113+ or Safari 18+.", true); return; }

  // ── load ─────────────────────────────────────────────────────────────────────
  const t0 = performance.now();
  mark("config+auth");
  status("loading case…");
  const meta = await metaP;
  const models = [...meta.models].sort((a, b) => a.bit - b.bit);
  // a payload built with a lower storage floor (web/worker/annotate_payloads.py --floor) exposes it
  SLIDER_LO_P = Math.max(1e-8, Math.min(1e-3, +(meta.quant as { storage_floor?: number }).storage_floor! || 1e-6));
  // previously saved review (v2 only: the earlier tool's saves are left alone and not loaded):
  // every anatomy's head, and the newest one's decisions, fetched while the case is prepared
  // saves kept in this browser (annotate/outbox.ts): this case's unsent ones go first, so what loads
  // is the newest; when the server cannot take them, the case opens from the browser's copy
  const outboxP = canWrite ? outboxAvailable() : Promise.resolve(false);
  const savedP = (async () => {
    if (await outboxP) {
      const mine = await unsent(cfg, caseId).catch(() => [] as SaveJob[]);
      if (mine.length) {
        status(`sending your last save of ${caseId} first…`);
        const failed = await drain(cfg, () => {}, caseId).catch(() => mine);
        const copy = failed.length ? await localCopy(cfg, caseId).catch(() => null) : null;
        if (copy) return fromLocalCopy(copy);
      }
    }
    const heads: (Record<string, unknown> | null)[] = [null, null, null, null];
    await Promise.all(models.map(async (md) => {
      const proj = cfg.projects[md.anatomy];
      if (proj) heads[md.bit] = await headAnnotation(proj.project_id, caseId).catch(() => null);
    }));
    const isV2 = (h: Record<string, unknown> | null) => !!h && (h.review as { schema?: number } | undefined)?.schema === 2;
    // every save writes the WHOLE case's decisions into each anatomy it saves: the newest is authoritative
    const latest = heads.filter(isV2).sort((a, b) => String(b!.created_at).localeCompare(String(a!.created_at)))[0] ?? null;
    let doc: ReviewDoc | null = null, error = "";
    const ref = latest?.review_ref as { blob_id: string; attachment: string } | null | undefined;
    if (ref?.blob_id) {
      const r = await authFetch(`couch/${encodeURIComponent(ref.blob_id)}/${encodeURIComponent(ref.attachment)}`);
      if (r.ok) doc = await r.json() as ReviewDoc;
      else error = `could not read the saved decisions (HTTP ${r.status})`;
    }
    return { heads, isV2, latest, doc, error };
  })();
  savedP.catch(() => {});
  /** The saved-work shape from a save that only this browser has (the server did not take it). */
  function fromLocalCopy(j: SaveJob) {
    const rb = j.blobs.find((b) => b.key === j.review);
    const doc = rb ? JSON.parse(new TextDecoder().decode(rb.bytes)) as ReviewDoc : null;
    const v2 = { review: { schema: 2 } };
    const heads = models.map((md) => (md.anatomy in j.complete ? { ...v2, complete: j.complete[md.anatomy] } : null)) as (Record<string, unknown> | null)[];
    const byBit: (Record<string, unknown> | null)[] = [null, null, null, null];
    models.forEach((md, k) => { byBit[md.bit] = heads[k]; });
    const isV2 = (h: Record<string, unknown> | null) => !!h && (h.review as { schema?: number } | undefined)?.schema === 2;
    return { heads: byBit, isV2, latest: { ...v2, notes: j.notes, rulers: j.rulers, created_at: j.createdAt } as Record<string, unknown>, doc,
      error: `Your last save of ${caseId} (${new Date(j.createdAt).toLocaleString()}) has not reached ${cfg.db} yet` +
        (j.error ? ` (${j.error})` : "") + ": opened from this browser's copy; it is sent again automatically." };
  }
  // The CT and the four models' probability codes, converted to what the viewer uses: read from
  // the browser's cache when already prepared (the previous case prepares this one in the
  // background), else downloaded and converted in parallel workers (annotate/prep-client.ts).
  const prep = await openCase(caseId, cfg.payloadBase, meta, (m) => status(m));
  mark(prep.fromCache === 5 ? "prepared (cached)" : `prepare (${prep.fromCache}/5 cached)` + (prep.progressive ? ", CT arriving" : ""));
  // a CT stored as slabs arrives while the case is already open: each slab shows as it comes in
  const prog = prep.progressive ?? null;
  let ctDoneMsg = "";                  // the status once a CT that arrived slab by slab is complete
  const n = meta.grid.dims[0] * meta.grid.dims[1] * meta.grid.dims[2];
  // nothing is accepted until the annotator says so: the label volume starts empty
  const st = new CaseState(meta, new Uint8Array(n), prep.sparse);
  const rv = new Review(st, cfg.user);
  mark("case-state");
  /** Set with the views' controls (below): keeps a view's drag from outliving its button. */
  let guardDrag: (c: HTMLCanvasElement) => void = () => {};
  // each model's basins (annotate/basins.ts: findings that touch stay apart), built in workers
  // while the reader is on step 1 (the CT); a model's step shows … until its basins are in
  let uiReady = false, basinGen = 0;
  const basinWorkers = new Map<number, Worker>();
  const basinsArrived = (m: number) => {
    if (!uiReady) return;                           // the first render reads them
    if (typeof tab === "number" && st.slotOf(tab) === m) recompute(); else renderTabs();
    if (tab === "finish") renderFinish();
  };
  const startBasins = () => {
    const gen = ++basinGen, floorVox = rv.minVox();
    for (const m of rv.basinsNeeded()) {
      basinWorkers.get(m)?.terminate();
      const t1 = performance.now();
      const local = () => { if (gen === basinGen && rv.setBasins(m, buildBasins(st.sparse[m], st.dims, floorVox, SPLIT_H))) basinsArrived(m); };
      let w: Worker;
      try { w = new Worker(new URL("lnq-annotate-basins.js", location.href), { type: "module", name: `lnq-basins ${models[m].anatomy}` }); }
      catch { setTimeout(local, 0); continue; }
      basinWorkers.set(m, w);
      w.onmessage = (e: MessageEvent<{ basins?: Basins; error?: string }>) => {
        w.terminate(); if (basinWorkers.get(m) === w) basinWorkers.delete(m);
        if (gen !== basinGen) return;
        if (!e.data.basins) { console.warn(`basins ${models[m].anatomy}: ${e.data.error}; building them here`); local(); return; }
        loadTiming[`basins-${models[m].anatomy}`] = Math.round(performance.now() - t1);
        if (rv.setBasins(m, e.data.basins)) basinsArrived(m);
      };
      w.onerror = (ev) => { ev.preventDefault(); w.terminate(); basinWorkers.delete(m); console.warn(`basins worker: ${ev.message}; building them here`); local(); };
      const sp = st.sparse[m];
      w.postMessage({ id: m, idx: sp.idx, code: sp.code, dims: st.dims, floorVox, h: SPLIT_H });
    }
  };
  startBasins();

  const complete = [false, false, false, false];
  status("checking Chronicle for saved work…");
  const { heads, isV2, latest, doc: savedDoc, error: savedError } = await savedP;
  for (const md of models) if (isV2(heads[md.bit])) complete[md.bit] = !!heads[md.bit]!.complete;
  const oldSaves = heads.filter((h) => h && !isV2(h)).length;
  if (savedDoc) rv.restore(savedDoc);
  if (savedError) status(savedError, true);
  const fromCopy = /has not reached/.test(savedError ?? "");
  if (latest?.notes) ($("notes") as HTMLTextAreaElement).value = String(latest.notes);
  const isVec3 = (p: unknown): p is Vec3 => Array.isArray(p) && p.length === 3 && p.every((x) => Number.isFinite(x));
  const savedRulers: Ruler[] = ((latest?.rulers as unknown[] | undefined) ?? [])
    .filter((r): r is Ruler => !!r && typeof r === "object" && isVec3((r as Ruler).p1) && isVec3((r as Ruler).p2) && ORIENTS.includes((r as Ruler).plane))
    .map((r) => ({ n: +r.n || 0, name: String(r.name ?? "").slice(0, 60), p1: [...r.p1] as Vec3, p2: [...r.p2] as Vec3, plane: r.plane,
      created_at: String(r.created_at ?? ""), created_by: String(r.created_by ?? "") }));
  st.dirty.clear();
  st.log("open", { case: caseId, app_version: APP_VERSION, resumed: !!latest, old_saves_ignored: oldSaves,
    user: cfg.user, review_of: cfg.reviewOf ?? null, saved_by: latest?.created_by ?? null });
  mark("saved-work");

  if (prep.ct.dims.join() !== st.dims.join()) { status(`CT dims ${prep.ct.dims} != payload ${st.dims}`, true); return; }

  status("uploading to GPU…");
  const gpu = await gpuP;
  const dev = gpu.device;
  mark("gpu-init");
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const srgb = (preferred + "-srgb") as GPUTextureFormat;
  const ctHalf = prep.ctHalf;                      // kept for the data probe's HU readout and the 3D view
  const ctTex = createCtTextureFromHalf(dev, ctHalf, st.dims);
  mark("gpu-ct");
  // a new texture is all zeros, as the label volume starts: only what the restore set is uploaded
  // (st.changedBoxes, on the first frame)
  const labels = new LabelTexture(dev, st, false);
  mark("gpu-labels");
  const ijkToRAS = meta.grid.ijkToRAS;
  const p2t = patientToTextureFromIjkToRAS(ijkToRAS, st.dims as Vec3);
  const [rasLo, rasHi] = volumeAABBFromIjkToRAS(ijkToRAS, st.dims as Vec3);

  const slice = new SliceRenderer(gpu, srgb);
  slice.setVolume(p2t, rasLo, rasHi);
  slice.setTextures(ctTex);
  slice.setLabelOverlay(labels.tex, labels.palette, 1);
  slice.setOverlayOpacity(0.35);
  slice.setOutlineOpacity(1.0);
  slice.setOutlineWidth(2);
  slice.setWindowLevel(350, 40);
  // the mosaic's renderer: the same volumes; its pan and zoom are the tiles' SHARED view, relative
  // to each tile's finding (see withTile)
  const ms = new SliceRenderer(gpu, srgb);
  ms.setVolume(p2t, rasLo, rasHi);
  ms.setTextures(ctTex);
  ms.setLabelOverlay(labels.tex, labels.palette, 1);
  ms.setOverlayOpacity(0.35);
  ms.setOutlineOpacity(1.0);
  ms.setOutlineWidth(2);
  ms.setWindowLevel(350, 40);
  /** The mosaic's orientation (null: the views), its slice (voxels from each finding's peak along
   *  the normal), and its field of view in mm (kept when it is closed and reopened). */
  let mosaic: Orientation | null = null;
  let mosK = 0, mosFovMm = 0;

  // ── canvases ─────────────────────────────────────────────────────────────────
  const cv: Record<string, HTMLCanvasElement> = {}, ov: Record<string, HTMLCanvasElement> = {};
  const cx: Record<string, GPUCanvasContext> = {};
  for (const o of ORIENTS) {
    cv[o] = $("c-" + o) as HTMLCanvasElement;
    ov[o] = $("o-" + o) as HTMLCanvasElement;
    cx[o] = cv[o].getContext("webgpu") as GPUCanvasContext;
    cx[o].configure({ device: dev, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
  }
  const fit = (c: HTMLCanvasElement) => {
    const r = Math.min(globalThis.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * r)), h = Math.max(1, Math.round(c.clientHeight * r));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  };

  // ── geometry ─────────────────────────────────────────────────────────────────
  const m4 = ijkToRAS;
  const ijkToRas = (p: number[]): Vec3 => [0, 1, 2].map((r) => m4[r * 4] * p[0] + m4[r * 4 + 1] * p[1] + m4[r * 4 + 2] * p[2] + m4[r * 4 + 3]) as Vec3;
  const A = [[m4[0], m4[1], m4[2]], [m4[4], m4[5], m4[6]], [m4[8], m4[9], m4[10]]];
  const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  const inv = [
    [(A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det, (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det, (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det],
    [(A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det, (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det, (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det],
    [(A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det, (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det, (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det],
  ];
  const rasToIjkF = (r: Vec3): number[] => {
    const d = [r[0] - m4[3], r[1] - m4[7], r[2] - m4[11]];
    return [0, 1, 2].map((a) => inv[a][0] * d[0] + inv[a][1] * d[1] + inv[a][2] * d[2]);
  };
  const rasToIjk = (r: Vec3): Vec3i => rasToIjkF(r).map(Math.round) as Vec3i;

  const off: Record<Orientation, number> = { axial: 0.5, coronal: 0.5, sagittal: 0.5 };
  /** Move the slices of `views` to pass through a point -- always onto a VOXEL CENTRE. A plane half
   *  way between two voxel centres is a tie that the renderer's nearest-voxel pick and our rounding
   *  can break differently, so a brush stroke would land on the slice next to the one shown. */
  const jumpTo = (ras: Vec3, views: Orientation[] = ORIENTS) => {
    const c = ijkToRas(rasToIjk(ras));
    for (const o of views) off[o] = slice.offset01Along(o, c);
  };
  /** Re-centre a view's plane on the nearest voxel centre (after a wheel/arrow step). */
  const snapPlane = (o: Orientation) => {
    const [w, h] = cssWH(o);
    const f = rasToIjkF(slice.viewToRas(o, off[o], 0.5, 0.5, w / h));
    const a = NORMAL_AXIS[o];
    const p = [0, 0, 0];
    p[a] = Math.round(f[a]);
    const c = ijkToRas(p);
    off[o] = slice.offset01Along(o, c);
  };

  // ── linked zoom/pan: one shared focus point + one scale (mm per screen pixel) ──
  let linkZoom = true;
  let focus: Vec3 = [(rasLo[0] + rasHi[0]) / 2, (rasLo[1] + rasHi[1]) / 2, (rasLo[2] + rasHi[2]) / 2];
  const cssWH = (o: Orientation) => [Math.max(1, cv[o].clientWidth), Math.max(1, cv[o].clientHeight)];
  /** The view shown alone (double-click), and whether the 3D view covers the views. */
  let maxView: Orientation | null = null;
  let max3d = false;
  /** Slice views laid out (a maximized view hides the other two; they have no size meanwhile). */
  const laidOut = () => ORIENTS.filter((o) => !maxView || o === maxView);
  /** Slice views to render: the laid-out ones, unless the 3D view covers them all. */
  const shown = (o: Orientation) => !mosaic && !max3d && (!maxView || o === maxView);
  const vsKey = (o: Orientation) => JSON.stringify(slice.getViewState()[o]);
  const lastVS: Record<string, string> = {};
  const rememberVS = () => { for (const o of ORIENTS) lastVS[o] = vsKey(o); };
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const isWhole = () => ORIENTS.every((o) => { const v = slice.getViewState()[o]; return Math.abs(v.zoom - 1) < 1e-3 && !v.panU && !v.panV; });
  const mmPerPx = (o: Orientation) => { const [w, h] = cssWH(o); return slice.mirrorFrame(o, w / h).fovX / w; };
  const applyLinked = (scale: number, except?: Orientation) => {
    for (const o of laidOut()) {
      if (o === except) continue;
      const [w, h] = cssWH(o);
      slice.setMirrorFrame(o, focus, scale * w, scale * h);
    }
    rememberVS();
  };
  const syncFrom = (src: Orientation) => {
    const [w, h] = cssWH(src);
    const f = slice.mirrorFrame(src, w / h);
    const b = slice.basisOf(src);
    const d = [f.centerRAS[0] - focus[0], f.centerRAS[1] - focus[1], f.centerRAS[2] - focus[2]];
    const du = dot(d, b.uDir), dv = dot(d, b.vDir);
    focus = [0, 1, 2].map((a) => focus[a] + b.uDir[a] * du + b.vDir[a] * dv) as Vec3;
    applyLinked(f.fovX / w, src);
  };
  /** Keep the current zoom but bring a point into view in the other views. */
  const recenter = (ras: Vec3, except?: Orientation) => {
    if (isWhole()) return;
    const scale = mmPerPx(except ?? laidOut()[0]);
    focus = ras;
    applyLinked(scale, except);
  };
  let focusBox: { lo: number[]; hi: number[] } | null = null;
  const frameBox = (lo: number[], hi: number[], pad = 0.3, minMm = 70) => {
    focusBox = { lo, hi };
    const c = ijkToRas([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]);
    jumpTo(c);
    focus = c;
    const ext = [0, 1, 2].map((a) => (hi[a] - lo[a] + 1) * st.spacing[a]);
    const span = Math.max(minMm, Math.max(...ext) * (1 + pad));
    const minSide = Math.min(...laidOut().map((o) => Math.min(...cssWH(o))));
    applyLinked(span / minSide);
    wholeSaved = null; updateZoomBtn();
  };
  type VS = ReturnType<SliceRenderer["getViewState"]>;
  let wholeSaved: { vs: VS; focus: Vec3 } | null = null;
  const updateZoomBtn = () => { $("zoom-toggle").innerHTML = wholeSaved || isWhole() ? "Zoom in <kbd>z</kbd>" : "Whole scan <kbd>z</kbd>"; };
  const toggleWhole = () => {
    if (!wholeSaved && isWhole()) {
      // zoom in on the cluster being edited, else the last focus, else the axial centre
      const box = edit ? (edit.ce.extentBox ?? { lo: edit.c.lo, hi: edit.c.hi }) : focusBox;
      if (box) frameBox(box.lo, box.hi);
      else {
        const c = rasToIjk(slice.viewToRas("axial", off.axial, 0.5, 0.5, cssWH("axial")[0] / cssWH("axial")[1]));
        frameBox(c, c);
      }
      st.log("zoom", { whole: false });
    } else if (wholeSaved) {
      slice.setViewState(wholeSaved.vs); focus = wholeSaved.focus; wholeSaved = null; rememberVS();
      st.log("zoom", { whole: false });
    } else {
      wholeSaved = { vs: JSON.parse(JSON.stringify(slice.getViewState())), focus: [...focus] as Vec3 };
      slice.setViewState({ axial: { panU: 0, panV: 0, zoom: 1 }, coronal: { panU: 0, panV: 0, zoom: 1 }, sagittal: { panU: 0, panV: 0, zoom: 1 } });
      rememberVS();
      st.log("zoom", { whole: true });
    }
    updateZoomBtn(); renderEdit(); drawAll();
  };

  // ── state ────────────────────────────────────────────────────────────────────
  // checking someone's reads starts on their decisions; a read starts on the CT
  let tab: Tab = cfg.reviewOf ? "decisions" : "ct";
  let edit: Edit | null = null;
  let brush: "none" | "paint" | "erase" = "none";
  let sphere = false;
  let sortMode: "size" | "pos" = "size";
  let overlaysHidden = false;
  let showOthers = false;
  let fillOpacity = 0.35;
  let activeView: Orientation = "axial";
  let unsaved = false;
  /** Accepted clusters drawn as outlines only, no fill (per-viewer setting, o). */
  let outlineMode = false;
  try { outlineMode = localStorage.getItem("lnqa.outline") === "1"; } catch { /* storage blocked */ }
  try { sphere = localStorage.getItem("lnqa.sphere") === "1"; } catch { /* storage blocked */ }
  /** Where the last click landed: b paints a new cluster from there. */
  let lastClick: { ijk: Vec3i; ras: Vec3 } | null = null;
  /** A shift+move jump: a cross at the point, for a moment, in every view it falls in. */
  let jumpMark: { ras: Vec3; until: number } | null = null;
  // rulers (c): drawn in ruler mode; an end or the line can be dragged in any mode but paint/erase
  const rulers: Ruler[] = savedRulers;
  let rulerSeq = rulers.reduce((mx, r) => Math.max(mx, r.n), 0);
  let rulerMode = false;
  let rulersDirty = false;
  /** The ruler last drawn, moved or picked in the list: what Delete removes when none is hovered. */
  let rulerSel: number | null = null;
  let rulerDraw: { o: Orientation; p1: Vec3; p2: Vec3; x0: number; y0: number; far: number } | null = null;
  let rulerEdit: { o: Orientation; n: number; end: 0 | 1 | 2; p1: Vec3; p2: Vec3; moved: boolean; from?: { at: Vec3; p1: Vec3; p2: Vec3 } } | null = null;
  let rulerHover: { o: Orientation; n: number; end: 0 | 1 | 2 } | null = null;
  /** This press belongs to a ruler (drawing one, or dragging one): it is not a click on a cluster. */
  let rulerConsumed = false;

  const modelTabs = models.map((md) => md.bit);
  const slotNow = () => typeof tab === "number" ? st.slotOf(tab) : -1;
  const anatName = (bit: number) => models[st.slotOf(bit)].anatomy;
  const anatColor = (bit: number) => models[st.slotOf(bit)].color;

  // ── drawing ──────────────────────────────────────────────────────────────────
  const syncGpu = () => {
    const b = takeChangedBox(st);
    if (b) labels.upload(b.lo, b.hi);
  };
  const sliceIndex = (o: Orientation) => {
    const [w, h] = cssWH(o);
    return rasToIjk(slice.viewToRas(o, off[o], 0.5, 0.5, w / h))[NORMAL_AXIS[o]];
  };
  const drawOverlay = (o: Orientation) => {
    const c = ov[o], g = cv[o];
    if (c.width !== g.width || c.height !== g.height) { c.width = g.width; c.height = g.height; }
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, c.width, c.height);
    const k = sliceIndex(o), nk = st.dims[NORMAL_AXIS[o]];
    $("l-" + o).textContent = `${o} ${Math.min(nk, Math.max(1, k + 1))} / ${nk}`;
    if (prog && prog.count < prog.loaded.length) drawArriving(o, ctx, c.width, c.height, k);
    if (!overlaysHidden && showAnat && anat) drawAnatFill(o, ctx, c.width, c.height, k);
    if (!overlaysHidden && typeof tab === "number") {
      drawCand(o, ctx, c.width, c.height);
      if (edit && brush === "none") {         // where the cluster being edited is, in every view
        const p = slice.rasToView(o, off[o], edit.ras, c.width / c.height);
        drawCross(ctx, p.u * c.width, p.v * c.height, { color: "rgba(255,255,255,0.85)", size: 14, gap: 7 });
      }
      drawNear(o, ctx, c.width, c.height);
      drawAnat(o, ctx, c.width, c.height);
      drawAnts(o, ctx, c.width, c.height);
      drawBrush(o, ctx, c.width, c.height);
    }
    drawJump(o, ctx, c.width, c.height);
    drawRulers(o, ctx, c.width, c.height);
  };

  // ── outlines on a slice: the unset clusters (CAND), and the extent being edited (ants) ──────
  type Loops = { key: unknown; k: number; a: number; a1: number; a2: number; lo1: number; lo2: number; loops: number[][] };
  /** Loops of the voxels whose label passes `test`, on slice k across axis a, over a box. */
  const loopsIn = (a: 0 | 1 | 2, k: number, lo: ArrayLike<number>, hi: ArrayLike<number>, test: (v: number) => boolean, key: unknown = null,
    src: ArrayLike<number> = st.seg): Loops => {
    const a1 = ((a + 1) % 3) as 0 | 1 | 2, a2 = ((a + 2) % 3) as 0 | 1 | 2;
    let loops: number[][] = [];
    if (k >= lo[a] && k <= hi[a] && hi[a1] >= lo[a1] && hi[a2] >= lo[a2]) {
      const w = hi[a1] - lo[a1] + 1, h = hi[a2] - lo[a2] + 1;
      const stride = [1, st.dims[0], st.dims[0] * st.dims[1]];
      const base = k * stride[a] + lo[a1] * stride[a1] + lo[a2] * stride[a2];
      const mask = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        const row = base + y * stride[a2];
        for (let x = 0; x < w; x++) if (test(src[row + x * stride[a1]])) mask[y * w + x] = 1;
      }
      loops = maskLoops(mask, w, h);
    }
    return { key, k, a, a1, a2, lo1: lo[a1], lo2: lo[a2], loops };
  };
  /** Loops of `bit` on view o's slice over a box (cached until the key or the slice changes). */
  const loopsOf = (o: Orientation, cache: Partial<Record<Orientation, Loops | null>>, key: unknown, box: { lo: Vec3i; hi: Vec3i } | null, bit: number): Loops | null => {
    if (!box) return null;
    const a = NORMAL_AXIS[o], k = sliceIndex(o);
    const c = cache[o];
    if (c && c.key === key && c.k === k) return c;
    const res = loopsIn(a, k, box.lo, box.hi, (v) => (v & bit) !== 0, key);
    cache[o] = res;
    return res;
  };
  const pathOf = (o: Orientation, c: Loops, W: number, H: number) =>
    pathWith(c, (p) => { const q = slice.rasToView(o, off[o], p, W / H); return [q.u * W, q.v * H]; });
  const pathWith = (c: Loops, toScreen: (ras: Vec3) => number[]) => {
    // the slice plane maps voxel-corner coordinates to the screen affinely: three points give it
    const at = (px: number, py: number) => {
      const p = [0, 0, 0];
      p[c.a] = c.k; p[c.a1] = c.lo1 + px - 0.5; p[c.a2] = c.lo2 + py - 0.5;
      return toScreen(ijkToRas(p));
    };
    const O = at(0, 0), X = at(1, 0), Y = at(0, 1);
    const ex = [X[0] - O[0], X[1] - O[1]], ey = [Y[0] - O[0], Y[1] - O[1]];
    const path = new Path2D();
    for (const l of c.loops) {
      for (let i = 0; i < l.length; i += 2) {
        const x = O[0] + l[i] * ex[0] + l[i + 1] * ey[0], y = O[1] + l[i] * ex[1] + l[i + 1] * ey[1];
        if (i) path.lineTo(x, y); else path.moveTo(x, y);
      }
      path.closePath();
    }
    return path;
  };
  // the unset clusters of the current tab: the model's colour, a dark halo under it
  const candCache: Partial<Record<Orientation, Loops | null>> = {};
  let candStamp = 0;
  let candBox: { lo: Vec3i; hi: Vec3i } | null = null;
  const refreshCand = () => {
    const m = slotNow();
    rv.showCand(m);
    candStamp++;
    candBox = null;
    if (m >= 0) for (const c of rv.unset(m).list) {
      candBox = candBox ? { lo: candBox.lo.map((v, a) => Math.min(v, c.lo[a])) as Vec3i, hi: candBox.hi.map((v, a) => Math.max(v, c.hi[a])) as Vec3i }
        : { lo: [...c.lo] as Vec3i, hi: [...c.hi] as Vec3i };
    }
  };
  const drawCand = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    if (typeof tab !== "number") return;
    const c = loopsOf(o, candCache, candStamp, candBox, CAND);
    if (!c || !c.loops.length) return;
    const path = pathOf(o, c, W, H), dpr = W / Math.max(1, ov[o].clientWidth);
    ctx.save();
    ctx.lineJoin = "round";
    ctx.lineWidth = 3.2 * dpr; ctx.strokeStyle = "rgba(0,0,0,0.65)"; ctx.stroke(path);
    ctx.lineWidth = 1.6 * dpr; ctx.strokeStyle = hex(brighter(anatColor(tab))); ctx.stroke(path);
    ctx.restore();
  };
  /** While the CT arrives: say so, and on an axial slice that has not arrived yet, say that. */
  const drawArriving = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number, k: number) => {
    const p = prog!, dpr = W / Math.max(1, ov[o].clientWidth);
    const here = o !== "axial" || (k >= 0 && k < st.dims[2] && p.loaded[Math.floor(k / p.slabs.slab)] === 1);
    ctx.save();
    ctx.font = `${12 * dpr}px system-ui, sans-serif`;
    ctx.fillStyle = "rgba(255,204,51,0.9)";
    ctx.textAlign = "left";
    ctx.fillText(`CT arriving · ${p.count} / ${p.loaded.length}`, 8 * dpr, H - 10 * dpr);
    if (!here) {
      ctx.font = `${15 * dpr}px system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText("this slice has not arrived yet", W / 2, H / 2);
    }
    ctx.restore();
  };
  // another class's claim next to the open finding (Steve, 2026-12-28): a tab draws only its own
  // class, so voxels accepted as another class (or rejected from another model's list) next to the
  // finding are shaded in that class's colour (red: rejected), and the editor offers to take them over
  let nearKey = "", nearList: Cluster[] = [];
  const nearNow = (): Cluster[] => {
    if (!edit || typeof tab !== "number") return [];
    const key = `${edit.c.key}:${extentVoxels()}:${editStamp}:${rv.version}:${edit.bit}`;
    if (key !== nearKey) { nearKey = key; nearList = rv.touching(edit.ce.voxels(), edit.bit, edit.c.model); }
    return nearList;
  };
  const nearCache: Partial<Record<Orientation, { key: string; k: number; parts: { loops: Loops; col: number[] }[] }>> = {};
  const drawNear = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    const near = nearNow();
    if (!near.length) return;
    const k = sliceIndex(o);
    let c = nearCache[o];
    if (!c || c.key !== nearKey || c.k !== k) {
      const parts = near.slice(0, 6).map((n) => ({
        loops: loopsIn(NORMAL_AXIS[o], k, n.lo, n.hi, n.status === "accepted" ? (v) => (v & (1 << n.anatomy)) !== 0
          : (v) => (v & REJ) !== 0 && (v & ANAT_MASK) === 0),
        col: n.status === "accepted" ? anatColor(n.anatomy) : [255, 70, 80] }));
      c = nearCache[o] = { key: nearKey, k, parts };
    }
    const dpr = W / Math.max(1, ov[o].clientWidth);
    ctx.save();
    ctx.lineJoin = "round";
    for (const p of c.parts) {
      if (!p.loops.loops.length) continue;
      const path = pathOf(o, p.loops, W, H), [r, g, b] = p.col;
      ctx.fillStyle = `rgba(${r},${g},${b},0.35)`; ctx.fill(path, "evenodd");
      ctx.lineWidth = 3 * dpr; ctx.strokeStyle = "rgba(0,0,0,0.6)"; ctx.stroke(path);
      ctx.lineWidth = 1.6 * dpr; ctx.strokeStyle = `rgb(${r},${g},${b})`; ctx.stroke(path);
    }
    ctx.restore();
  };
  // anatomy from a whole-body segmentation (annotate/anatomy.ts; Steve, 2026-12-28): loaded after the
  // case opens, when the case has it; a case without it has no anatomy flags and says so
  let anat: Anatomy | null = null, anatState: "loading" | "none" | "ok" = "loading", anatStamp = 0;
  const anatCache = new Map<string, AnatFlag[]>();
  const anatFlagsOf = (c: Cluster): AnatFlag[] => {
    if (!anat || c.status === "rejected" || !c.voxels.length) return [];
    const k = `${c.key}:${c.anatomy}:${c.voxels.length}:${c.voxels[0]}:${anatStamp}`;
    let f = anatCache.get(k);
    if (!f) {
      if (anatCache.size > 5000) anatCache.clear();
      f = anatomyFlags(anat, c.voxels, c.anatomy, (b) => anatName(b));
      anatCache.set(k, f);
    }
    return f;
  };
  // the structure an open finding lies inside, outlined (dotted, cyan) near it
  const anatOutlineCache: Partial<Record<Orientation, { key: string; k: number; loops: Loops }>> = {};
  const drawAnat = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    if (!edit || !anat) return;
    const f = anatFlagsOf(edit.c).find((x) => x.kind === "overlap");
    if (!f || f.label == null) return;
    const lbl = f.label, A = anat, k = sliceIndex(o), key = `${edit.c.key}:${lbl}:${anatStamp}`;
    let c = anatOutlineCache[o];
    if (!c || c.key !== key || c.k !== k) {
      const pad = 24, lo = edit.c.lo.map((v) => Math.max(0, v - pad)) as Vec3i, hi = edit.c.hi.map((v, a) => Math.min(st.dims[a] - 1, v + pad)) as Vec3i;
      c = anatOutlineCache[o] = { key, k, loops: loopsIn(NORMAL_AXIS[o], k, lo, hi, (v) => v === lbl, null, A.labels) };
    }
    if (!c.loops.loops.length) return;
    const path = pathOf(o, c.loops, W, H), dpr = W / Math.max(1, ov[o].clientWidth);
    ctx.save();
    ctx.lineWidth = 2.6 * dpr; ctx.strokeStyle = "rgba(0,0,0,0.55)"; ctx.stroke(path);
    ctx.setLineDash([2 * dpr, 3 * dpr]); ctx.lineWidth = 1.4 * dpr; ctx.strokeStyle = "#5fd7ff"; ctx.stroke(path);
    ctx.restore();
  };
  // the segmentation itself, when the Display panel asks for it (Steve, 2026-12-28): each slice's labels
  // as one image in the slice plane, drawn under the outlines
  let showAnat = false, anatAlpha = 45, anatLut: Uint8Array | null = null;
  try { showAnat = localStorage.getItem("lnqa.anat") === "1"; anatAlpha = +(localStorage.getItem("lnqa.anatAlpha") ?? 45) || 45; } catch { /* storage blocked */ }
  const anatImg: Partial<Record<Orientation, { key: string; canvas: HTMLCanvasElement }>> = {};
  const drawAnatFill = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number, k: number) => {
    const A = anat!, a = NORMAL_AXIS[o], a1 = ((a + 1) % 3) as 0 | 1 | 2, a2 = ((a + 2) % 3) as 0 | 1 | 2;
    if (k < 0 || k >= st.dims[a]) return;
    const key = `${k}:${anatStamp}:${anatAlpha}`;
    let img = anatImg[o];
    if (!img || img.key !== key) {
      const w = st.dims[a1], h = st.dims[a2], stride = [1, st.dims[0], st.dims[0] * st.dims[1]];
      const canvas = img?.canvas ?? document.createElement("canvas");
      canvas.width = w; canvas.height = h;
      const c2 = canvas.getContext("2d")!, id = c2.createImageData(w, h), px = id.data;
      const lut = anatLut ??= anatomyColors(A), alpha = Math.round(anatAlpha * 2.55);
      for (let y = 0; y < h; y++) {
        const row = k * stride[a] + y * stride[a2];
        for (let x = 0; x < w; x++) {
          const l = A.labels[row + x * stride[a1]];
          if (!l) continue;
          const q = (y * w + x) * 4;
          px[q] = lut[l * 4]; px[q + 1] = lut[l * 4 + 1]; px[q + 2] = lut[l * 4 + 2]; px[q + 3] = alpha;
        }
      }
      c2.putImageData(id, 0, 0);
      img = anatImg[o] = { key, canvas };
    }
    // the slice plane maps voxel corners to the screen affinely: three points give it
    const at = (px: number, py: number) => {
      const p = [0, 0, 0]; p[a] = k; p[a1] = px - 0.5; p[a2] = py - 0.5;
      const q = slice.rasToView(o, off[o], ijkToRas(p), W / H); return [q.u * W, q.v * H];
    };
    const O = at(0, 0), X = at(1, 0), Y = at(0, 1);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.setTransform(X[0] - O[0], X[1] - O[1], Y[0] - O[0], Y[1] - O[1], O[0], O[1]);
    ctx.drawImage(img.canvas, 0, 0);
    ctx.restore();
  };
  const setShowAnat = (on: boolean) => {
    showAnat = on;
    try { localStorage.setItem("lnqa.anat", on ? "1" : "0"); } catch { /* storage blocked */ }
    ($("show-anat") as HTMLInputElement).checked = on;
    st.log("show-anatomy", { on });
    drawAll();
  };
  const renderAnatState = () => {
    const el = document.getElementById("anat-state");
    if (!el) return;
    el.innerHTML = anatState === "ok" && anat ? `${escHtml(anat.doc.tool)} ${escHtml(anat.doc.version)} ✓ <span class="muted">(${escHtml(anat.doc.tasks.join(", "))}; flags in the lists; names in the probe)</span>`
      : anatState === "loading" ? `loading…` : `not available for this case yet (no anatomy flags)`;
    const cb = document.getElementById("show-anat") as HTMLInputElement | null;
    if (cb) { cb.disabled = !anat; cb.checked = showAnat && !!anat; }
  };
  // marching ants: the extent of the cluster being edited
  const antsCache: Partial<Record<Orientation, Loops | null>> = {};
  let antsPhase = 0, antsTimer = 0;
  const antsKey = () => edit ? `${edit.c.key}:${st.pending ? st.pending.count : 0}:${editStamp}` : null;
  let editStamp = 0;
  const antsOf = (o: Orientation) => edit ? loopsOf(o, antsCache, antsKey(), edit.ce.extentBox, PREVIEW) : null;
  const drawAnts = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    const c = antsOf(o);
    if (!c || !c.loops.length) return;
    const path = pathOf(o, c, W, H), dpr = W / Math.max(1, ov[o].clientWidth);
    ctx.save();
    ctx.lineJoin = "miter";
    ctx.lineWidth = 1.75 * dpr;
    ctx.strokeStyle = "#000"; ctx.stroke(path);
    ctx.setLineDash([5 * dpr, 5 * dpr]); ctx.lineDashOffset = -antsPhase * dpr;
    ctx.strokeStyle = "#fff"; ctx.stroke(path);
    ctx.restore();
    if (!antsTimer) antsTimer = setInterval(tickAnts, 80);
  };
  const tickAnts = () => {
    if (!edit || overlaysHidden || document.hidden) { clearInterval(antsTimer); antsTimer = 0; return; }
    antsPhase = (antsPhase + 1) % 10;
    if (mosaic) { const t = tiles.get(edit.c.key); if (t) drawTile(t, false); return; }
    for (const o of ORIENTS) if (shown(o)) drawOverlay(o);
  };

  // ── jump: shift+move (no button) over a view or the 3D view moves the slices there ──────────
  const drawJump = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    if (!jumpMark || performance.now() > jumpMark.until) return;
    const qq = slice.rasToView(o, off[o], jumpMark.ras, W / H);
    if (qq.u < 0 || qq.u > 1 || qq.v < 0 || qq.v > 1) return;
    drawCross(ctx, qq.u * W, qq.v * H, { color: "#5fd3ff", size: 16, gap: 5 });
  };
  const offscreen = (o: Orientation, ras: Vec3) => {
    const [w, h] = cssWH(o), qq = slice.rasToView(o, off[o], ras, w / h);
    return qq.u < 0.04 || qq.u > 0.96 || qq.v < 0.04 || qq.v > 0.96;
  };
  let jumpLogged = 0, jumpClear = 0;
  /** Move the slices to a point: every view for a 3D pick, the other views for a slice view. */
  const jumpSlices = (ras: Vec3, from: Orientation | "3d") => {
    const views = from === "3d" ? ORIENTS : ORIENTS.filter((o) => o !== from);
    jumpTo(ras, views);
    // zoomed in: bring the point into view where it fell outside (the zoom stays)
    if (!isWhole() && views.some((o) => laidOut().includes(o) && offscreen(o, ras))) recenter(ras, from === "3d" ? undefined : from);
    jumpMark = { ras, until: performance.now() + 1500 };
    clearTimeout(jumpClear); jumpClear = setTimeout(() => drawAll(), 1600);
    const now = performance.now();
    if (now - jumpLogged > 800) { jumpLogged = now; st.log("jump", { from, ijk: rasToIjk(ras) }); }
    drawAll();
  };

  // ── rulers: drawing (PCCT-Reader's caliper style) ────────────────────────────
  const CAL = "#ffd166", CAL_HI = "#fff1c2";
  const HANDLE_PX = 12, LINE_PX = 6, NEW_MIN_PX = 8, NEW_MIN_MM = 2;
  const rulerLen = (p1: Vec3, p2: Vec3) => Math.hypot(p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]);
  /** A ruler shows in views of the plane it was drawn in, on its own slice (half a voxel either side). */
  const rulerVisible = (o: Orientation, r: { plane: Orientation; p1: Vec3 }) => {
    if (r.plane !== o) return false;
    const [w, h] = cssWH(o);
    return Math.abs(slice.rasToView(o, off[o], r.p1, w / h).distMm) <= st.spacing[NORMAL_AXIS[o]] / 2 + 0.01;
  };
  const rulerLabel = (r: Ruler, p1 = r.p1, p2 = r.p2) => `${r.n}${r.name ? ` ${r.name}` : ""}  ${rulerLen(p1, p2).toFixed(1)} mm`;
  const drawRulers = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    if (!rulers.length && !(rulerDraw && rulerDraw.o === o)) return;
    const dpr = W / Math.max(1, ov[o].clientWidth);
    const at = (p: Vec3) => { const qq = slice.rasToView(o, off[o], p, W / H); return [qq.u * W, qq.v * H] as const; };
    ctx.save();
    ctx.lineCap = "round";
    ctx.font = `600 ${12.5 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    ctx.textBaseline = "middle";
    /** Dark halo under a bright line, ring handles, and a boxed label clear of the line. */
    const one = (p1: Vec3, p2: Vec3, label: string, opts: { dashed?: boolean; hot?: boolean; hoverEnd?: 0 | 1 | 2; sel?: boolean }) => {
      const [ax, ay] = at(p1), [bx, by] = at(p2);
      const col = opts.hot ? CAL_HI : CAL;
      ctx.setLineDash(opts.dashed ? [6 * dpr, 4 * dpr] : []);
      ctx.strokeStyle = "rgba(0,0,0,0.85)"; ctx.lineWidth = 5 * dpr;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = 2.2 * dpr;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      ctx.setLineDash([]);
      for (const [end, x, y] of [[1, ax, ay], [2, bx, by]] as const) {
        const big = opts.hoverEnd === end;
        ctx.beginPath(); ctx.arc(x, y, (big ? 7 : 5) * dpr, 0, Math.PI * 2);
        ctx.fillStyle = big ? col : "rgba(0,0,0,0.55)"; ctx.fill();
        ctx.lineWidth = 3.5 * dpr; ctx.strokeStyle = "rgba(0,0,0,0.85)"; ctx.stroke();
        ctx.lineWidth = 1.8 * dpr; ctx.strokeStyle = col; ctx.stroke();
      }
      // label beside the end further right, nudged off the line and kept inside the view
      const [ex, ey] = bx >= ax ? [bx, by] : [ax, ay];
      const tw = ctx.measureText(label).width, pad = 5 * dpr, bh = 19 * dpr;
      let lx = ex + 10 * dpr, ly = ey - 16 * dpr;
      if (lx + tw + 2 * pad > W) lx = ex - 10 * dpr - tw - 2 * pad;
      ly = Math.max(bh / 2 + 2, Math.min(H - bh / 2 - 2, ly));
      ctx.fillStyle = "rgba(0,0,0,0.78)";
      ctx.beginPath(); ctx.roundRect(lx, ly - bh / 2, tw + 2 * pad, bh, 4 * dpr); ctx.fill();
      ctx.lineWidth = (opts.sel ? 2 : 1) * dpr; ctx.strokeStyle = col; ctx.stroke();
      ctx.fillStyle = col; ctx.fillText(label, lx + pad, ly + 0.5 * dpr);
    };
    for (const r of rulers) {
      if (!rulerVisible(o, r)) continue;
      const e = rulerEdit?.n === r.n ? rulerEdit : null;
      const p1 = e?.p1 ?? r.p1, p2 = e?.p2 ?? r.p2;
      const hov = rulerHover?.o === o && rulerHover.n === r.n ? rulerHover : null;
      one(p1, p2, rulerLabel(r, p1, p2), { hot: !!e || !!hov || rulerSel === r.n, hoverEnd: e ? e.end : hov ? hov.end : 0, sel: rulerSel === r.n });
    }
    if (rulerDraw && rulerDraw.o === o) one(rulerDraw.p1, rulerDraw.p2, `${rulerLen(rulerDraw.p1, rulerDraw.p2).toFixed(1)} mm`, { dashed: true, hot: true });
    ctx.restore();
  };
  /** The ruler part under (u, v): the nearest end within HANDLE_PX, else a line within LINE_PX
   *  (end 0, moves the whole ruler). Ends win, so a short ruler can still be resized. */
  const rulerHit = (o: Orientation, u: number, v: number): { n: number; end: 0 | 1 | 2 } | null => {
    const [w, h] = cssWH(o);
    let best: { n: number; end: 0 | 1 | 2 } | null = null, bestD = HANDLE_PX;
    let line: { n: number; end: 0 } | null = null, lineD = LINE_PX;
    const px = u * w, py = v * h;
    for (const r of rulers) {
      if (!rulerVisible(o, r)) continue;
      const a = slice.rasToView(o, off[o], r.p1, w / h), b = slice.rasToView(o, off[o], r.p2, w / h);
      for (const [end, qq] of [[1, a], [2, b]] as const) {
        const d = Math.hypot(qq.u * w - px, qq.v * h - py);
        if (d <= bestD) { bestD = d; best = { n: r.n, end }; }
      }
      const ax = a.u * w, ay = a.v * h, bx = b.u * w, by = b.v * h, L2 = (bx - ax) ** 2 + (by - ay) ** 2;
      const s = L2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / L2)) : 0;
      const d = Math.hypot(ax + s * (bx - ax) - px, ay + s * (by - ay) - py);
      if (d <= lineD) { lineD = d; line = { n: r.n, end: 0 }; }
    }
    return best ?? line;
  };
  const drawSlice = (o: Orientation) => {
    fit(cv[o]);
    slice.setPlane(o, off[o]);
    slice.renderToView(cx[o].getCurrentTexture().createView({ format: srgb }), cv[o].width, cv[o].height);
    drawOverlay(o);
  };
  let rafPending = 0;
  const drawAll = () => {
    if (rafPending) return;
    rafPending = requestAnimationFrame(() => {
      rafPending = 0; syncGpu();
      if (mosaic) { renderMosaic(); return; }          // it covers the views: they wait
      if (fill3dPending) { fill3dPending = false; fill3dNow(); }
      for (const o of ORIENTS) if (shown(o)) drawSlice(o);
      view3d.render();
    });
  };

  // ── 3D: bones + the current model's clusters ─────────────────────────────────
  const c3 = $("c3d") as HTMLCanvasElement;
  // the bones fill in after the first frame (or slab by slab as the CT arrives)
  const view3d = new View3D(gpu, srgb, c3, st, ctHalf, () => drawAll(), true);
  if (!prog) {
    const nz = st.dims[2], step = Math.ceil(nz / 4);
    for (let z = 0; z < nz; z += step) setTimeout(() => { view3d.updateCt(ctHalf, z, Math.min(nz, z + step)); drawAll(); }, 50 + z / step * 30);
  }
  mark("3d");
  if (prog) {
    const [dx, dy] = st.dims, sv = dx * dy, K = prog.loaded.length;
    let first = true;
    prog.onSlab((z0, z1) => {
      dev.queue.writeTexture({ texture: ctTex, origin: [0, 0, z0] }, ctHalf.subarray(z0 * sv, z1 * sv),
        { bytesPerRow: dx * 2, rowsPerImage: dy }, [dx, dy, z1 - z0]);
      view3d.updateCt(ctHalf, z0, z1);
      if (first) { first = false; loadTiming["ct-first-slab"] = Math.round(performance.now() - t0); }
      if (prog.count < K) status(`CT arriving: ${prog.count} / ${K} slabs — you can start reading`);
      drawAll();
    });
    prog.done.then(() => {
      showNext();
      const s = (performance.now() - t0) / 1000;
      loadTiming["ct-complete"] = Math.round(s * 1000);
      st.log("ct-complete", { ms: loadTiming["ct-complete"], first_slab_ms: loadTiming["ct-first-slab"] ?? null, slabs: K });
      ctDoneMsg = `${st.dims.join("×")} · CT complete in ${s.toFixed(1)} s`;
      status(ctDoneMsg);
    }, (e) => status(`the CT did not finish loading: ${(e as Error).message} — reload the page`, true));
  }
  let fill3dPending = false;
  const fill3d = () => { fill3dPending = true; drawAll(); };
  const fill3dNow = () => {
    const m = slotNow();
    if (m < 0 || typeof tab !== "number") return;
    const bit = tab;
    const unset = rv.unset(m).list.filter((c) => !edit || c.key !== edit.c.key).map((c) => c.voxels);
    const acc = rv.decided.filter((c) => c.status === "accepted" && c.anatomy === bit).map((c) => c.voxels);
    const ed = edit ? (edit.ce.edited ? edit.ce.voxels() : st.pending?.voxels ?? null) : null;
    view3d.fill(unset, acc, ed);
  };
  const setModel3d = () => {
    // a model tab: its model; the Decisions tab: the open finding's class
    const bit = typeof tab === "number" ? tab : tab === "decisions" && edit ? edit.bit : -1;
    const m = bit >= 0 ? st.slotOf(bit) : -1;
    if (m < 0) { view3d.setModel(-1, [0, 0, 0]); return; }
    let extra: { lo: Vec3i; hi: Vec3i } | null = null;
    for (const c of rv.decided) if (c.anatomy === bit) {
      extra = extra ? { lo: extra.lo.map((v, a) => Math.min(v, c.lo[a])) as Vec3i, hi: extra.hi.map((v, a) => Math.max(v, c.hi[a])) as Vec3i } : { lo: c.lo, hi: c.hi };
    }
    view3d.setModel(m, anatColor(bit), extra);
    fill3d();
  };
  // click (a press without a drag) in 3D: open the cluster under the pointer; shift+move: jump there
  let picking = false, pickNext: [number, number] | null = null;
  const pick3dJump = async (u: number, v: number) => {
    if (picking) { pickNext = [u, v]; return; }
    picking = true;
    try {
      const p = await view3d.pick(u, v);
      if (p) jumpSlices(p, "3d");
    } catch (err) { console.warn("3D pick failed", err); }
    finally {
      picking = false;
      if (pickNext) { const [a, b] = pickNext; pickNext = null; void pick3dJump(a, b); }
    }
  };
  /** The cluster of the current tab nearest a 3D point (its box, padded by 3 mm, contains it). */
  const clusterNear = (p: Vec3): Cluster | null => {
    if (typeof tab !== "number") return null;
    const f = rasToIjkF(p), pad = st.spacing.map((s) => 3 / s);
    const t = rv.tab(tab);
    let best: Cluster | null = null, bv = Infinity;
    for (const c of [...t.unset, ...t.decided]) {
      if ([0, 1, 2].some((a) => f[a] < c.lo[a] - pad[a] || f[a] > c.hi[a] + pad[a])) continue;
      const vol = (c.hi[0] - c.lo[0] + 1) * (c.hi[1] - c.lo[1] + 1) * (c.hi[2] - c.lo[2] + 1);
      if (vol < bv) { bv = vol; best = c; }
    }
    return best;
  };
  let down3d: { x: number; y: number; t: number } | null = null, click3dTimer = 0;
  c3.addEventListener("pointerdown", (e) => { if (e.button === 0 && !e.shiftKey) down3d = { x: e.clientX, y: e.clientY, t: performance.now() }; });
  c3.addEventListener("pointerup", (e) => {
    const d = down3d; down3d = null;
    if (!d || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4 || performance.now() - d.t > 600) return;
    const r = c3.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
    clearTimeout(click3dTimer);
    click3dTimer = setTimeout(async () => {
      const p = await view3d.pick(u, v).catch(() => null);
      const c = p ? clusterNear(p) : null;
      if (c) openCluster(c);
      else if (p) jumpSlices(p, "3d");
    }, 360);
  });
  c3.addEventListener("pointermove", (e) => {
    if (!e.shiftKey || e.buttons !== 0) return;
    const r = c3.getBoundingClientRect();
    void pick3dJump((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  });
  c3.addEventListener("dblclick", (e) => { e.preventDefault(); clearTimeout(click3dTimer); setMax3d(!max3d); });
  ($("bone") as HTMLInputElement).oninput = (e) => {
    const v = +(e.target as HTMLInputElement).value;
    $("bone-v").textContent = `${v} HU`;
    view3d.setBoneHu(v);
  };
  ($("bone") as HTMLInputElement).onchange = (e) => { st.log("bone-hu", { hu: +(e.target as HTMLInputElement).value }); (e.target as HTMLElement).blur(); };

  // ── the steps: CT, the four models, Finish, numbered, in order; Decisions beside them ───────
  const steps: Tab[] = ["ct", ...modelTabs, "finish"];
  /** A step's number (1-6); 0 for the Decisions tab, which is not a step. */
  const stepNo = (t: Tab) => steps.indexOf(t) + 1;
  const stepLabel = (t: Tab) => `${stepNo(t)}: ${tabName(t)}`;
  /** The step after this one (from the Decisions tab: Finish). */
  const nextStep = (): Tab | null => tab === "decisions" ? "finish" : steps[steps.indexOf(tab) + 1] ?? null;
  const tabName = (t: Tab) => {
    if (t === "ct") return "CT";
    if (t === "finish") return "Finish";
    if (t === "decisions") return "Decisions";
    const a = short(anatName(t));
    return a[0].toUpperCase() + a.slice(1);
  };
  const renderTabs = () => {
    const nav = $("tabs");
    nav.innerHTML = "";
    for (const t of steps) {
      const b = document.createElement("button");
      b.classList.toggle("cur", t === tab);
      const no = `<span class="no">${stepNo(t)}:</span>`;
      if (typeof t === "number") {
        const pg = rv.progress(t);
        if (complete[t] && pg.unset > 0) { complete[t] = false; st.dirty.add(t); }
        const count = pg.pending ? `${pg.decided}/…${complete[t] ? " ✓" : ""}`
          : pg.total ? `${pg.decided}/${pg.total}${complete[t] ? " ✓" : ""}` : complete[t] ? "none ✓" : "none";
        b.classList.toggle("done", !pg.pending && pg.unset === 0);
        b.style.borderLeftColor = hex(anatColor(t));
        b.innerHTML = `<span class="tn">${no} ${tabName(t)}</span><span class="tc">${count}</span>`;
        b.title = pg.pending ? `step ${stepNo(t)}, ${anatName(t)}: separating touching findings…`
          : `step ${stepNo(t)}, ${anatName(t)}: ${pg.decided} decided, ${pg.unset} unset`;
      } else {
        const all = modelTabs.every((x) => complete[x]);
        b.classList.toggle("done", t === "finish" && all);
        b.innerHTML = `<span class="tn">${no} ${tabName(t)}</span><span class="tc">${t === "ct" ? "read the scan" : all ? "complete ✓" : "save, next case"}</span>`;
        b.title = t === "ct" ? "step 1: read the scan, with no overlays" : "step 6: mark the case complete, save, and go on to the next case";
      }
      b.onclick = () => { b.blur(); setTab(t); };
      nav.appendChild(b);
    }
    // Next, under the steps (from Finish: save, and the next case)
    const nb = $("b-next") as HTMLButtonElement, ns = nextStep();
    if (ns !== null) { nb.textContent = `Next ▸ ${stepLabel(ns)}`; nb.title = `]: step ${stepNo(ns)}, ${tabName(ns)}`; }
    else if (canWrite) { nb.textContent = "Save & next case ▸"; nb.title = "save this case, then open the next one"; }
    else { nb.textContent = "Next case ▸"; nb.title = "view only: open the next case (nothing is saved)"; }
    // the Decisions tab: not a step
    const rows = dRows(), left = cfg.reviewOf ? rows.filter((c) => !checkedByMe(c)).length : 0;
    $("b-decisions").classList.toggle("cur", tab === "decisions");
    $("dec-n").textContent = cfg.reviewOf ? (rows.length ? `${left} to check` : "none") : String(rv.decided.length || "");
    $("b-decisions").title = cfg.reviewOf ? `${cfg.reviewOf}'s decisions: ${rows.length} pass the filter, ${left} not checked yet` : "every decision, in the order made";
    const tot = modelTabs.map((t) => rv.progress(t)).reduce((a, p) => ({ d: a.d + p.decided, u: a.u + p.unset, w: a.w || p.pending }), { d: 0, u: 0, w: false });
    $("progress").textContent = `${tot.d} decided · ${tot.u}${tot.w ? "+" : ""} unset`;
  };
  const setTab = (t: Tab) => {
    if (t === tab) return;
    if (edit && !leaveEdit()) return;
    if (rulerMode) setRulerMode(false);
    tab = t;
    st.log("tab", { tab: typeof t === "number" ? anatName(t) : t });
    applyTabDisplay();
  };
  /** What the views show for the current tab: the CT alone, one model, or every class. */
  const applyTabDisplay = () => {
    for (let b = 0; b < 4; b++) labels.visible[b] = tab === "finish" || tab === "decisions" || (typeof tab === "number" && (b === tab || showOthers));
    labels.writePalette();
    const pane = tab === "ct" ? "pane-ct" : tab === "finish" ? "pane-finish" : tab === "decisions" ? "pane-decisions" : "pane-model";
    for (const id of ["pane-ct", "pane-model", "pane-decisions", "pane-finish"]) $(id).classList.toggle("cur", id === pane);
    // one editor, shown in the tab it is used from, under the list
    const slot = $(tab === "decisions" ? "d-edit-slot" : "m-edit-slot");
    if ($("edit-box").parentElement !== slot) slot.appendChild($("edit-box"));
    // the mosaic is of a list: a model's findings or the decisions; the other steps have none
    if (mosaic && typeof tab !== "number" && tab !== "decisions") setMosaic(null);
    else if (mosaic) { mosK = 0; ms.setViewState({ [mosaic]: { panU: 0, panV: 0, zoom: ms.getViewState()[mosaic].zoom } }); }
    refreshCand();
    setModel3d();
    if (typeof tab === "number") thrSlider.value = String(codeToSlider(rv.thr[st.slotOf(tab)], TICKS, SLIDER_LO_P));
    renderPanel();
    drawAll();
  };
  const renderPanel = () => {
    renderTabs();
    if (typeof tab === "number") renderModelPane();
    else if (tab === "finish") renderFinish();
    else if (tab === "decisions") renderDecisions();
    renderEdit();
  };

  // ── a model tab: threshold, floor, the cluster list ──────────────────────────
  const thrSlider = $("thr") as HTMLInputElement;
  thrSlider.max = String(TICKS);
  const renderModelPane = () => {
    if (typeof tab !== "number") return;
    const bit = tab, m = st.slotOf(bit), md = models[m];
    $("m-title").innerHTML = `<span class="sw" style="background:${hex(md.color)};width:14px;height:14px"></span> ${tabName(bit)}
      <span class="muted" style="font-weight:400">model ${md.model}</span>`;
    $("thr-v").textContent = `p ≥ ${fmtP(pLo(rv.thr[m]))}`;
    const u = rv.unset(m), t = rv.tab(bit);
    $("thr-n").textContent = u.pending ? `separating touching findings… · ${t.decided.length} decided`
      : `${u.list.length} unset · ${t.decided.length} decided` + (u.hidden ? ` · ${u.hidden} smaller not listed` : "");
    ($("floor") as HTMLInputElement).value = String(rv.floorMl);
    ($("b-accept-rest") as HTMLButtonElement).disabled = !u.list.length;
    $("b-accept-rest").textContent = u.list.length ? `Accept the rest (${u.list.length})` : "Accept the rest";
    const cb = $("b-complete") as HTMLButtonElement;
    cb.disabled = u.pending || u.list.length > 0;
    cb.classList.toggle("on", complete[bit]);
    cb.textContent = complete[bit] ? "Complete ✓" : "Mark complete";
    cb.title = u.list.length ? `${u.list.length} finding${u.list.length > 1 ? "s" : ""} still unset` : "every finding of this model is decided";
    renderList();
  };
  /** The tab's rows: every cluster, decided or not, in the list order. */
  const rowsOf = (bit: number): Cluster[] => {
    const t = rv.tab(bit);
    const all = [...t.decided, ...t.unset];
    // a decided finding open in the editor is out of the decisions meanwhile: keep its row
    const open = edit?.lifted?.cluster;
    if (open && (open.anatomy === bit || open.model === st.slotOf(bit)) && !all.includes(open)) all.push(open);
    if (sortMode === "size") all.sort((a, b) => b.voxels.length - a.voxels.length || a.peakIdx - b.peakIdx);
    else {
      const s = (c: Cluster) => ijkToRas(st.ijkOf(c.peakIdx))[2];
      all.sort((a, b) => s(b) - s(a));
    }
    return all;
  };
  const chipOf = (c: Cluster, bit: number) => {
    const slot = st.slotOf(bit);
    if (c.status === "unset") return `<span class="st-unset">○ unset</span>`;
    if (c.status === "rejected") return `<span class="st-rej" title="rejected: a false positive">✗ rejected</span>`;
    if (c.anatomy !== bit) return `<span class="st-to">→ ${short(anatName(c.anatomy))}</span>`;
    if (c.model >= 0 && c.model !== slot) return `<span class="st-acc">✓ from ${short(models[c.model].anatomy)}</span>`;
    return `<span class="st-acc">✓ accepted</span>`;
  };
  /** An unset row's largest neighbour that another class holds (cached per decision version). */
  const heldCache = new Map<string, Cluster | null>();
  let heldVersion = -1;
  const touchingOf = (c: Cluster, bit: number): Cluster | null => {
    if (heldVersion !== rv.version) { heldCache.clear(); heldVersion = rv.version; }
    const k = `${c.key}:${bit}:${c.voxels.length}`;
    if (!heldCache.has(k)) heldCache.set(k, rv.touching(c.voxels, bit, c.model)[0] ?? null);
    return heldCache.get(k)!;
  };
  const renderList = () => {
    if (typeof tab !== "number") return;
    const bit = tab, body = $("c-body");
    const rows = rowsOf(bit);
    body.innerHTML = "";
    if (rv.unset(st.slotOf(bit)).pending && !rows.length) {
      body.innerHTML = `<tr><td class="muted" style="border:0">Separating touching findings… (a few seconds, once per case)</td></tr>`;
      return;
    }
    if (!rows.length) {
      body.innerHTML = `<tr><td class="muted" style="border:0">No findings at this threshold${rv.unset(st.slotOf(bit)).hidden ? " (only ones smaller than the floor)" : ""}.
        Lower the threshold to look for more, or click a missed node in a view (<kbd>b</kbd> paints one).</td></tr>`;
      return;
    }
    rows.slice(0, 400).forEach((c) => {
      const tr = document.createElement("tr");
      tr.dataset.key = c.key;
      tr.classList.toggle("cur", !!edit && edit.c.key === c.key);
      const ml = rv.ml(c);
      const flags = [ml >= LARGE_ML ? "≥50 mL" : "", c.edited ? "edited" : "", c.added ? "added" : "", c.bulk ? "bulk" : "", c.local ? "local thr" : "",
        c.confidence ? `conf ${c.confidence}` : "", c.checks.length ? "agreed" : "", overridden(c) ? `overrode ${overridden(c)!.by}` : ""].filter(Boolean).join(" · ");
      const rival = rv.rivals(c)[0];
      const rivalTxt = rival ? `the ${models[rival.slot].anatomy} model is at least as sure here (p ${fmtP(pLo(rival.code))})` : "";
      const held = c.status === "unset" ? touchingOf(c, bit) : null;
      const af = anatFlagsOf(c);
      const afHtml = af.map((f) => f.level === "flag" ? `<span class="warn" title="${escHtml(f.text)}">⚠ ${escHtml(f.short)}</span>`
        : `<span class="anote" title="a note to check: ${escHtml(f.text)}">ⓘ ${escHtml(f.short)}</span>`).join(" · ");
      const heldTxt = held ? `touches #${held.id}, ${fmtMl(rv.ml(held))} mL ${held.status === "accepted" ? `accepted as ${anatName(held.anatomy)}` : "rejected from another list"}: open it to see` : "";
      tr.title = `${c.id ? `#${c.id} · ` : ""}${fmtMl(ml)} mL · peak p ${fmtP(pLo(c.peak))}${flags ? ` · ${flags}` : ""}${rival ? ` · ⚠ ${rivalTxt}` : ""}${held ? ` · ⚠ ${heldTxt}` : ""}${af.map((f) => ` · ${f.level === "flag" ? "⚠" : "ⓘ"} ${f.text}`).join("")} — click to open`;
      tr.innerHTML = `<td class="muted">${c.id ? `#${c.id}` : "·"}</td><td>${chipOf(c, bit)}</td>
        <td style="text-align:right">${fmtMl(ml)} mL</td>
        <td class="flag">${rival ? `<span class="warn" title="${rivalTxt}: check the class">⚠ ${short(models[rival.slot].anatomy)}</span>${flags || held || afHtml ? " · " : ""}` : ""}${held ? `<span class="warn" title="${heldTxt}">⚠ touches ${held.status === "accepted" ? short(anatName(held.anatomy)) : "rejected"}</span>${flags || afHtml ? " · " : ""}` : ""}${afHtml}${afHtml && flags ? " · " : ""}${flags}</td>
        <td style="text-align:right"><button data-acc title="accept">✓</button> <button data-rej title="reject: a false positive">✗</button></td>`;
      tr.onclick = (ev) => { if (!(ev.target as HTMLElement).closest("button")) openCluster(c); };
      (tr.querySelector("button[data-acc]") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); quickDecide(c, "accepted"); };
      (tr.querySelector("button[data-rej]") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); quickDecide(c, "rejected"); };
      body.appendChild(tr);
    });
    if (rows.length > 400) body.insertAdjacentHTML("beforeend", `<tr><td colspan="5" class="muted">… ${rows.length - 400} more (raise the threshold)</td></tr>`);
    scrollToCur();
  };
  const scrollToCur = (bodyId = "c-body", listId = "clist") => {
    const row = document.querySelector(`#${bodyId} tr.cur`) as HTMLElement | null, list = $(listId);
    if (row && (row.offsetTop < list.scrollTop || row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight)) {
      list.scrollTop = row.offsetTop - list.clientHeight / 3;
    }
  };

  // ── the Decisions tab: every decision in the order made, filtered by confidence (Steve, 2026-12-26) ──
  // Reading: your own decisions, to look again at the doubtful ones. Checking someone's reads
  // (?review=<reader>): theirs, to agree with or override, starting with those below a cutoff.
  const cutKey = `lnqa.dcut.${cfg.reviewOf ? "check" : "own"}`;
  let dCut = cfg.reviewOf ? "3" : "all", dUnrated = false;
  try { dCut = localStorage.getItem(cutKey) ?? dCut; dUnrated = localStorage.getItem(cutKey + ".unrated") === "1"; } catch { /* storage blocked */ }
  const passes = (c: Cluster) => dCut === "all" || (c.confidence == null ? dUnrated : c.confidence <= +dCut);
  const dRows = (): Cluster[] => rv.inOrder(edit?.lifted?.cluster).filter(passes);
  /** The decision this one replaced, when someone other than its author made it. */
  const overridden = (c: Cluster) => { const h = c.history[c.history.length - 1]; return h && h.by !== c.by ? h : null; };
  /** Checking: this user has agreed with it, or decided it over someone else's decision. */
  const checkedByMe = (c: Cluster) => c.checks.some((k) => k.by === cfg.user) || (c.by === cfg.user && !!overridden(c));
  const decisionText = (status: string, anatomy: number, model: number) => status === "rejected" ? "✗ false positive"
    : `✓ ${short(anatName(anatomy))}${model >= 0 && models[model].bit !== anatomy ? ` <span class="muted">from ${short(models[model].anatomy)}</span>` : ""}`;
  const renderDecisions = () => {
    const all = rv.inOrder(edit?.lifted?.cluster), rows = all.filter(passes), order = new Map(all.map((c, k) => [c.key, k + 1]));
    const unrated = all.filter((c) => c.confidence == null).length;
    const left = rows.filter((c) => !checkedByMe(c)).length;
    const total = all.reduce((t, c) => t + c.timeS, 0);
    ($("d-cut") as HTMLSelectElement).value = dCut;
    ($("d-unrated") as HTMLInputElement).checked = dUnrated;
    ($("d-unrated") as HTMLInputElement).disabled = dCut === "all";
    $("d-title").textContent = cfg.reviewOf ? `${cfg.reviewOf}'s decisions` : "Your decisions";
    $("d-sum").innerHTML = all.length
      ? `${rows.length} of ${all.length} shown · ${unrated} without a confidence` + (cfg.reviewOf ? ` · <b>${left}</b> shown not checked yet` : "") +
        ` · ${fmtS(total)} deciding`
      : "none yet";
    const body = $("d-body");
    body.innerHTML = "";
    if (!rows.length) {
      body.innerHTML = `<tr><td class="muted" style="border:0">${all.length ? "No decision passes the filter: raise the cutoff, or tick “no confidence too”."
        : "No decisions yet. They are listed here in the order they are made, with their confidence and the time each took."}</td></tr>`;
      return;
    }
    body.insertAdjacentHTML("beforeend", `<tr class="hd"><td>#</td><td>finding</td><td>decision</td><td style="text-align:right">mL</td>
      <td title="confidence, 1 (low) to 5 (high)">conf</td><td style="text-align:right" title="active time since the previous decision">time</td><td>by</td><td></td></tr>`);
    for (const c of rows.slice(0, 600)) {
      const tr = document.createElement("tr");
      tr.dataset.key = c.key;
      tr.classList.toggle("cur", !!edit && edit.c.key === c.key);
      tr.classList.toggle("checked", !!cfg.reviewOf && checkedByMe(c));
      const was = overridden(c);
      const note = [c.checks.length ? `agreed: ${c.checks.map((k) => escHtml(k.by)).join(", ")}` : "",
        was ? `was ${was.status === "rejected" ? "✗" : `✓ ${short(anatName(was.anatomy))}`} (${escHtml(was.by)}${was.confidence ? `, conf ${was.confidence}` : ""})` : "",
        c.bulk ? "accept the rest" : "", c.edited ? "edited" : "", c.added ? "added" : ""].filter(Boolean).join(" · ");
      tr.innerHTML = `<td class="muted">${order.get(c.key)}</td>
        <td style="white-space:nowrap"><span class="sw" style="background:${hex(anatColor(c.anatomy))}"></span> #${c.id}</td>
        <td class="${c.status === "rejected" ? "st-rej" : "st-acc"}">${decisionText(c.status, c.anatomy, c.model)}</td>
        <td style="text-align:right">${fmtMl(rv.ml(c))}</td>
        <td class="conf c${c.confidence ?? 0}">${c.confidence ?? "–"}</td>
        <td style="text-align:right" class="muted">${fmtS(c.timeS)}</td>
        <td class="muted">${escHtml(c.by)}</td>
        <td class="flag">${note}</td>`;
      tr.title = `#${c.id} · decided ${new Date(c.decidedAt).toLocaleString()} by ${c.by} · ${fmtS(c.timeS)} since the previous decision` +
        (c.openS ? `, ${fmtS(c.openS)} open` : "") + " — click to open";
      tr.onclick = () => openCluster(c);
      body.appendChild(tr);
    }
    if (rows.length > 600) body.insertAdjacentHTML("beforeend", `<tr><td colspan="8" class="muted">… ${rows.length - 600} more (lower the cutoff)</td></tr>`);
    scrollToCur("d-body", "dlist");
  };
  ($("d-cut") as HTMLSelectElement).onchange = (e) => {
    dCut = (e.target as HTMLSelectElement).value;
    try { localStorage.setItem(cutKey, dCut); } catch { /* storage blocked */ }
    st.log("decisions-filter", { cut: dCut, unrated: dUnrated });
    (e.target as HTMLElement).blur(); renderPanel();
  };
  ($("d-unrated") as HTMLInputElement).onchange = (e) => {
    dUnrated = (e.target as HTMLInputElement).checked;
    try { localStorage.setItem(cutKey + ".unrated", dUnrated ? "1" : "0"); } catch { /* storage blocked */ }
    st.log("decisions-filter", { cut: dCut, unrated: dUnrated });
    (e.target as HTMLElement).blur(); renderPanel();
  };
  /** n / p on the Decisions tab: the next / previous row (checking: the next one not checked yet). */
  const dStep = (dir: 1 | -1, fromKey: string | null, afterDecision = false) => {
    const rows = dRows(), N = rows.length;
    if (!N) { toast(rv.decided.length ? "No decision passes the filter" : "No decisions yet"); return; }
    const at = fromKey ? rows.findIndex((c) => c.key === fromKey) : -1;
    const seq: Cluster[] = [];
    for (let k = 1; k <= N; k++) {
      const j = at < 0 ? (dir > 0 ? k - 1 : N - k) : (((at + dir * k) % N) + N) % N;
      if (j !== at) seq.push(rows[j]);
    }
    const next = cfg.reviewOf ? seq.find((c) => !checkedByMe(c)) ?? (afterDecision ? undefined : seq[0]) : seq[0];
    if (!next) {
      toast(cfg.reviewOf ? "Every decision shown is checked — Finish, then Save & next" : "That was the only one");
      return;
    }
    openCluster(next);
  };
  // one recompute at a time, always at the slider's LATEST value
  let recomputeBusy = false, recomputeAgain = false;
  const recompute = () => {
    if (recomputeBusy) { recomputeAgain = true; return; }
    recomputeBusy = true;
    setTimeout(() => {
      refreshCand(); followEdit(); renderModelPane(); renderTabs(); renderEdit(); fill3d(); drawAll();
      recomputeBusy = false;
      if (recomputeAgain) { recomputeAgain = false; recompute(); }
    }, 0);
  };
  thrSlider.addEventListener("input", () => {
    if (typeof tab !== "number") return;
    rv.thr[st.slotOf(tab)] = sliderToCode(+thrSlider.value, TICKS, SLIDER_LO_P);
    $("thr-v").textContent = `p ≥ ${fmtP(pLo(rv.thr[st.slotOf(tab)]))}`;
    recompute();
  });
  // while the global threshold is dragged the mosaic's tiles keep their places (new ones at the end)
  thrSlider.addEventListener("pointerdown", () => { thrHeld = true; });
  const thrReleased = () => { if (!thrHeld) return; thrHeld = false; syncTiles(); drawAll(); };
  thrSlider.addEventListener("pointerup", thrReleased);
  thrSlider.addEventListener("pointercancel", thrReleased);
  thrSlider.addEventListener("change", () => {
    thrReleased();
    if (typeof tab !== "number") return;
    const m = st.slotOf(tab);
    st.log("threshold", { anatomy: anatName(tab), code: rv.thr[m], p: pLo(rv.thr[m]) });
    st.dirty.add(tab); markUnsaved(); thrSlider.blur();
  });
  ($("floor") as HTMLInputElement).onchange = (e) => {
    const v = +(e.target as HTMLInputElement).value;
    if (!(v >= 0)) return;
    rv.floorMl = v;
    startBasins();                                  // the basins depend on the floor: rebuilt
    $("floor-hint").textContent = Math.abs(v - 0.065) < 1e-9 ? "(5 mm sphere)" : `(${(Math.cbrt(v * 1000 * 6 / Math.PI)).toFixed(1)} mm sphere)`;
    st.log("floor", { ml: v });
    for (const b of modelTabs) st.dirty.add(b);
    markUnsaved(); recompute(); (e.target as HTMLElement).blur();
  };
  ($("sort") as HTMLSelectElement).onchange = (e) => { sortMode = (e.target as HTMLSelectElement).value as "size" | "pos"; (e.target as HTMLElement).blur(); renderList(); };

  // ── the cluster editor ───────────────────────────────────────────────────────
  const extSlider = $("extent") as HTMLInputElement;
  extSlider.max = String(TICKS);
  const banner = $("mode-banner");
  const extentVoxels = () => edit ? (edit.ce.edited ? edit.ce.voxels().length : st.pending?.count ?? 0) : 0;
  const renderEdit = () => {
    document.body.classList.toggle("editing", !!edit);
    document.body.classList.toggle("brush", brush !== "none");
    document.body.classList.toggle("ruler", rulerMode);
    $("b-paint").classList.toggle("on", brush === "paint");
    $("b-erase").classList.toggle("on", brush === "erase");
    $("b-disc").classList.toggle("on", !sphere);
    $("b-sphere").classList.toggle("on", sphere);
    $("b-ruler").classList.toggle("on", rulerMode);
    banner.classList.toggle("ruler", rulerMode && !edit);
    if (!edit) {
      banner.style.borderColor = "";
      if (rulerMode) {
        banner.style.display = "block";
        banner.innerHTML = `<b>RULER</b> · drag across a node in any view to measure it · drag an end to adjust it ·
          <kbd>c</kbd> / <kbd>esc</kbd> stop measuring`;
      } else banner.style.display = "none";
      syncTiles();
      return;
    }
    syncTiles();
    const e = edit, c = e.c, col = anatColor(e.bit), sw = `<span class="sw" style="background:${hex(col)}"></span>`;
    const vox = extentVoxels(), ml = vox * st.voxelMl;
    const from = c.model >= 0 ? models[c.model].anatomy : null;
    const what = c.status === "accepted" ? `✓ accepted as ${anatName(c.anatomy)}` : c.status === "rejected" ? "✗ rejected (false positive)" : c.added ? "added by you, not decided" : "unset";
    $("e-title").innerHTML = `${c.id ? `Finding #${c.id}` : "Finding"} ${sw} ${anatName(e.bit)} <span class="muted" style="font-weight:400">· ${what}</span>`;
    $("ext-v").textContent = e.ce.m >= 0 && !e.ce.locked ? `p ≥ ${fmtP(pLo(e.ce.code))}` : "—";
    $("ext-size").textContent = vox ? `${fmtMl(ml)} mL` : "empty";
    extSlider.disabled = e.ce.locked || e.ce.m < 0;
    $("e-note").innerHTML = e.ce.m < 0 ? "Painted by hand: paint (b) / erase (e) its extent, then Accept."
      : e.ce.locked ? "Extent painted: the local threshold no longer applies (u undoes the strokes)."
      : `${from ? `${from} model` : ""} peak p ${fmtP(pLo(e.ce.peak))} · <span class="ants" style="border:1px dashed #fff;padding:0 3px">dashes</span> = its extent` +
        (ml >= LARGE_ML ? ` · <span class="warn">${fmtMl(ml)} mL: check it is not a false positive (it may be a real bulky conglomerate)</span>` : "");
    // another model at least as sure: the class may be wrong (Steve, 2026-12-28)
    const rivals = c.status === "unset" || c.status === "accepted" ? rv.rivals(c) : [];
    if (rivals.length) {
      const r = rivals[0], ra = models[r.slot].anatomy;
      $("e-note").insertAdjacentHTML("beforeend", `<br><span class="warn">⚠ The ${ra} model is at least as sure here (p ${fmtP(pLo(r.code))};
        ${anatName(c.anatomy)} model p ${fmtP(pLo(r.own))}). If it is ${/^[aeiou]/.test(ra) ? "an" : "a"} ${ra} node, accept it as ${short(ra)} below.</span>`);
    }
    // anatomy: where it lies, and what it lies inside
    const aflags = c.status === "rejected" ? [] : anatFlagsOf(c);
    for (const f of aflags) $("e-note").insertAdjacentHTML("beforeend", f.level === "flag" ? `<br><span class="warn">⚠ ${escHtml(f.text)}</span>`
      : `<br><span class="anote">ⓘ ${escHtml(f.text)}</span>`);
    // decided voxels of another class touching it: say so, and offer to make them this class
    const near = nearNow(), ne = $("e-near");
    ne.style.display = near.length ? "block" : "none";
    ne.innerHTML = "";
    for (const n of near.slice(0, 3)) {
      const d = document.createElement("div");
      const ncol = n.status === "accepted" ? hex(anatColor(n.anatomy)) : "#ff6b75";
      const what = n.status === "accepted" ? `accepted as <b>${anatName(n.anatomy)}</b>`
        : `rejected from the ${n.model >= 0 ? short(models[n.model].anatomy) : "painted"} list`;
      d.innerHTML = `<span class="sw" style="background:${ncol}"></span> touches <b>#${n.id}</b> · ${fmtMl(rv.ml(n))} mL ${what}${n.by && n.by !== cfg.user ? ` by ${escHtml(n.by)}` : ""}
        <span class="muted">(shaded)</span> `;
      const b = document.createElement("button");
      b.textContent = n.status === "accepted" ? `Make it ${short(anatName(e.bit))}` : `Accept it as ${short(anatName(e.bit))}`;
      b.title = `#${n.id} becomes ${anatName(e.bit)}, joining this node (one undo step: esc, then u)`;
      b.onclick = () => { b.blur(); takeOver(n); };
      d.appendChild(b);
      ne.appendChild(d);
    }
    if (near.length > 3) ne.insertAdjacentHTML("beforeend", `<div class="muted">… and ${near.length - 3} more</div>`);
    const cls = $("e-class");
    cls.innerHTML = `<span class="muted">accept as</span>`;
    for (const md of models) {
      const b = document.createElement("button");
      b.innerHTML = `<span class="sw" style="background:${hex(md.color)}"></span> ${short(md.anatomy)}`;
      b.classList.toggle("on", md.bit === e.bit);
      const hint = rivals.some((r) => models[r.slot].bit === md.bit) || aflags.some((f) => f.level === "flag" && f.suggest === md.bit);
      b.classList.toggle("hint", hint);
      b.title = md.bit === e.bit ? `accept this finding as ${md.anatomy} (⏎, or 1–5 with a confidence)`
        : `accept this finding as ${md.anatomy} instead (reassign)${hint ? ` — the ${md.anatomy} model or region suggests it` : ""}`;
      b.onclick = () => { b.blur(); accept(md.bit); };
      cls.appendChild(b);
    }
    ($("b-reset") as HTMLButtonElement).style.display = c.status === "unset" ? "none" : "";
    // who decided it, how sure, how long it took; what it replaced; who agreed
    const who = $("e-who");
    if (c.status === "unset") who.style.display = "none";
    else {
      const was = overridden(c);
      who.style.display = "block";
      who.innerHTML = `<b>${c.by === cfg.user ? "you" : escHtml(c.by)}</b>: ${decisionText(c.status, c.anatomy, c.model)} · confidence <b>${c.confidence ?? "not given"}</b> · ` +
        `${fmtS(c.timeS)} to decide${c.openS ? ` (${fmtS(c.openS)} open)` : ""}` +
        (was ? ` · replaced ${escHtml(was.by)}'s ${decisionText(was.status, was.anatomy, -1)}${was.confidence ? ` (conf ${was.confidence})` : ""}` : "") +
        (c.checks.length ? ` · agreed: ${c.checks.map((k) => `${escHtml(k.by)}${k.confidence ? ` (conf ${k.confidence})` : ""}`).join(", ")}` : "");
    }
    for (const b of document.querySelectorAll<HTMLButtonElement>("#e-conf button[data-conf]")) b.classList.toggle("on", +b.dataset.conf! === e.conf);
    // someone else's decision: the same one again is an agreement, anything else overrides it
    const theirs = c.status !== "unset" && c.by !== cfg.user;
    $("b-accept").innerHTML = theirs && c.status === "accepted" && e.bit === c.anatomy ? "Agree <kbd>⏎</kbd>" : theirs ? "Override: accept <kbd>⏎</kbd>" : "Accept <kbd>⏎</kbd>";
    $("b-reject").innerHTML = theirs && c.status === "rejected" ? "Agree: false positive <kbd>r</kbd>" : theirs ? "Override: false positive <kbd>r</kbd>" : "Reject: false positive <kbd>r</kbd>";
    banner.style.display = "block";
    banner.style.borderColor = hex(brighter(col));
    banner.innerHTML = brush !== "none"
      // a brush is on: say so loudly, and how to get out of it
      ? `<b>${brush === "paint" ? "PAINTING" : "ERASING"}</b> ${sw} ${anatName(e.bit)} · ${sphere ? "sphere" : "disc"} ·
         click or drag in a view to ${brush} · <kbd>${brush === "paint" ? "b" : "e"}</kbd> or <kbd>esc</kbd> stop ${brush === "paint" ? "painting" : "erasing"} · <kbd>⏎</kbd> accept`
      : `<b>${c.id ? `FINDING #${c.id}` : "FINDING"}</b> ${sw} ${anatName(e.bit)}${vox ? ` · ${fmtMl(ml)} mL` : ""} ·
         <span class="ants">dashes</span> = its extent · <kbd>⏎</kbd> accept · <kbd>1</kbd>–<kbd>5</kbd> accept, that confident ·
         <kbd>r</kbd> reject · <kbd>⇧1</kbd>–<kbd>5</kbd> confidence only · <kbd>esc</kbd> back${isWhole() ? " · <kbd>z</kbd> zoom in" : ""}`;
  };

  const markUnsaved = () => {
    if (!canWrite) { $("save-state").textContent = "view only — changes are not saved"; return; }
    unsaved = true; $("save-state").textContent = "unsaved changes"; ($("save-state") as HTMLElement).style.color = "#ffcc33";
  };
  const editChanged = () => !!edit && edit.ce.steps > 0;
  /** Close the editor before doing something else: refused (with a message) when it has changes. */
  const leaveEdit = (): boolean => {
    if (!edit) return true;
    if (editChanged()) { toast("Accept, reject or go Back (esc) first: this finding has changes"); return false; }
    back();
    return true;
  };
  /** Open a cluster: its extent becomes the edit's (a decided one is taken out of the decisions
   *  meanwhile), the views move to it, the 3D view turns to it. */
  const openCluster = (c: Cluster, opts: { focusView?: Orientation | null } = {}) => {
    if (edit && edit.c.key === c.key) { goToCluster(c, opts.focusView ?? null); return; }
    if (edit) {
      // picking another finding closes this one undecided, with no Esc needed (Steve, 2026-12-26)
      dropEdit();
      // closing a decided one changes the unset list: open the one now listed under that key
      if (c.status === "unset" && !c.added && c.model >= 0) c = rv.unset(c.model).list.find((x) => x.key === c.key) ?? c;
    }
    if (tab !== "decisions" && (typeof tab !== "number" || !(c.status === "unset" || c.anatomy === tab || c.model === st.slotOf(tab)))) {
      // a cluster of another tab: go there first
      const t = c.status === "unset" ? models[c.model].bit : c.anatomy;
      if (t !== tab) { tab = t; st.log("tab", { tab: anatName(t), via: "cluster" }); applyTabDisplay(); }
    }
    if (rulerMode) setRulerMode(false);
    const lifted = c.status !== "unset" ? rv.lift(c) : null;
    const ce = new ClusterEdit(st, c, lifted, rv.grower(c));
    const bit = c.status === "accepted" ? c.anatomy : c.model >= 0 ? models[c.model].bit : c.anatomy;
    // the confidence starts as the decision's own when it is yours (to change it); else not given
    edit = { ce, c, lifted, bit, ras: ijkToRas(st.ijkOf(c.peakIdx)), openedT: st.clock(),
      conf: c.status !== "unset" && c.by === cfg.user ? c.confidence : null };
    labels.previewColor = anatColor(bit); labels.writePalette();
    if (c.model >= 0) extSlider.value = String(codeToSlider(ce.code, TICKS, SLIDER_LO_P));
    editStamp++;
    if (lifted) refreshCand();
    goToCluster(c, opts.focusView ?? null);
    st.log("open-cluster", { key: c.key, id: c.id, status: c.status, voxels: c.voxels.length, by: c.by || null, confidence: c.confidence });
    if (tab === "decisions") { setModel3d(); renderDecisions(); renderTabs(); }
    renderModelPane(); renderEdit(); fill3d(); drawAll();
  };
  const goToCluster = (c: Cluster, fromView: Orientation | null) => {
    const ras = ijkToRas(st.ijkOf(c.peakIdx));
    jumpTo(ras, fromView ? ORIENTS.filter((o) => o !== fromView) : ORIENTS);
    recenter(ras, fromView ?? undefined);
    focusBox = { lo: c.lo, hi: c.hi };
    if (c.voxels.length) view3d.lookAt(c.lo, c.hi);
    drawAll();
  };
  /** Another finding was picked: close this one undecided; any change to its extent is dropped,
   *  and the toast says so. */
  const dropEdit = () => {
    const e = edit;
    if (!e) return;
    const changed = editChanged();
    back();
    if (changed) toast(`${e.c.id ? `#${e.c.id}` : "The finding you were editing"}: not decided, so its changed extent was dropped`);
  };
  /** After the model's threshold moved: an open finding that is one of its unset ones, unchanged,
   *  follows the list (Steve, 2026-12-26). It takes its new extent, or becomes the finding it merged
   *  into; when the threshold leaves it out, it is closed. Decided, added or edited ones stay open. */
  const followEdit = () => {
    const e = edit;
    if (!e || e.lifted || e.c.added || e.c.status !== "unset" || e.ce.steps > 0 || typeof tab !== "number") return;
    const m = st.slotOf(tab);
    if (e.c.model !== m) return;
    const now = rv.unset(m).list.find((x) => x.key === e.c.key) ?? rv.clusterAt(e.c.peakIdx, m);
    if (now === e.c) return;
    endPaint();
    e.ce.close();
    if (!now) {
      edit = null; brush = "none";
      st.log("closed-by-threshold", { key: e.c.key, id: e.c.id, code: rv.thr[m] });
      return;
    }
    edit = { ...e, ce: new ClusterEdit(st, now, null, rv.grower(now)), c: now };
    editStamp++;
  };
  /** Close the editor without deciding: a decided cluster goes back exactly as it was. */
  const back = () => {
    if (!edit) return;
    endPaint();
    const e = edit;
    e.ce.close();
    if (e.lifted) rv.unlift(e.lifted);
    st.log("back", { key: e.c.key, changed: e.ce.steps > 0 });
    edit = null; brush = "none";
    refreshCand(); renderPanel(); fill3d(); drawAll();
  };
  /** Decide the cluster being edited, then go on to the next unset one. */
  const decideEdit = (status: "accepted" | "rejected", bit: number) => {
    const e = edit;
    if (!e) { toast("Open a finding first (click it, or n for the next unset one)"); return; }
    endPaint();
    const vox = e.ce.voxels();
    if (!vox.length) { toast("This finding's extent is empty: paint it (b), or go Back (esc)"); return; }
    const pos = rowsOf(typeof tab === "number" ? tab : e.bit).findIndex((c) => c.key === e.c.key);
    const openS = Math.round(st.activeMs(e.openedT, st.clock()) / 100) / 10;
    const was = e.lifted?.cluster ?? null;
    e.ce.close();
    const goOn = () => { if (tab === "decisions") dStep(1, e.c.key, true); else advance(pos); };
    // the same decision on the same voxels: someone else's is AGREED with; yours keeps its place
    // (only its confidence can change)
    if (was && was.status === status && (status === "rejected" || was.anatomy === bit) && sameVoxels(vox, was.voxels)) {
      rv.unlift(e.lifted!);
      edit = null; brush = "none";
      if (was.by !== cfg.user) {
        rv.check(was, { confidence: e.conf, openS });
        toast(`#${was.id}: you agree with ${was.by}${e.conf ? ` (confidence ${e.conf})` : ""} — u undoes`);
      } else if (rv.setConfidence(was, e.conf)) toast(`#${was.id}: confidence ${e.conf ?? "not given"} — u undoes`);
      else toast(`#${was.id}: unchanged`);
      afterDecision();
      goOn();
      return;
    }
    const d = rv.decide(e.c, vox, status, bit, { code: e.ce.code, edited: e.ce.edited, added: e.c.added, lifted: e.lifted,
      confidence: e.conf, openS });
    edit = null; brush = "none";
    if (!d) return;
    const over = was && was.by !== cfg.user ? ` over ${was.by}'s ${was.status === "rejected" ? "reject" : "accept"}` : "";
    toast((status === "rejected" ? `#${d.id} rejected as a false positive (${fmtMl(rv.ml(d))} mL)`
      : `#${d.id} accepted as ${anatName(bit)} (${fmtMl(rv.ml(d))} mL)`) + over + " — u undoes");
    afterDecision();
    goOn();
  };
  const sameVoxels = (a: Int32Array, b: Int32Array) => a.length === b.length && a.every((v, k) => v === b[k]);
  /** Shift+1..5 / the buttons: the open finding's confidence (the same number again clears it). */
  const setEditConf = (n: number) => {
    if (!edit) { toast("Open a finding first: shift+1…5 sets your confidence in its decision"); return; }
    edit.conf = edit.conf === n ? null : validConfidence(n);
    st.log("set-confidence", { key: edit.c.key, confidence: edit.conf });
    renderEdit();
  };
  const accept = (bit?: number) => decideEdit("accepted", bit ?? edit?.bit ?? 0);
  const reject = () => decideEdit("rejected", edit?.bit ?? 0);
  /** ✓ / ✗ in a row: decide that cluster as it is, without opening it. */
  const quickDecide = (c: Cluster, status: "accepted" | "rejected") => {
    if (edit && edit.c.key === c.key) { status === "accepted" ? accept() : reject(); return; }
    if (!leaveEdit()) return;
    const bit = status === "accepted" ? (c.status === "accepted" ? c.anatomy : c.model >= 0 ? models[c.model].bit : c.anatomy) : c.anatomy;
    if (c.status === status && (status === "rejected" || c.anatomy === bit)) {
      // the same decision again: agree with someone else's (checking from the list)
      if (c.by !== cfg.user && rv.check(c)) { toast(`#${c.id}: you agree with ${c.by} — u undoes`); afterDecision(); }
      return;
    }
    const lifted = c.status !== "unset" ? rv.lift(c) : null;
    const d = rv.decide(c, c.voxels, status, bit, { lifted });
    if (d) toast(`#${d.id} ${status === "accepted" ? `accepted as ${anatName(bit)}` : "rejected as a false positive"} — u undoes`);
    afterDecision();
  };
  const afterDecision = () => { markUnsaved(); refreshCand(); renderPanel(); fill3d(); drawAll(); };
  rv.flagger = (c: Cluster) => {
    const bit = c.anatomy, out: string[] = [];
    const r = rv.rivals(c)[0];
    if (r) out.push(`rival:${models[r.slot].anatomy}`);
    if (c.status === "unset") { const h = touchingOf(c, bit); if (h) out.push(`touches:${h.status === "accepted" ? anatName(h.anatomy) : "rejected"}`); }
    for (const f of anatFlagsOf(c)) out.push(f.code);
    return out;
  };
  /** "Make it <class>": a decided neighbour of the open finding that another class holds becomes the
   *  open finding's class (one undo step: esc, then u). The open finding stays open; a decided one
   *  is closed and reopened around it, so its own undo stays whole. */
  const takeOver = (nb: Cluster) => {
    const e = edit;
    if (!e) return;
    const bit = e.bit, key = e.c.key;
    const run = () => {
      const cur = rv.decided.find((x) => x.id === nb.id);
      if (!cur) return null;
      const d = rv.decide(cur, cur.voxels, "accepted", bit, { lifted: rv.lift(cur) });
      st.log("take-over", { id: nb.id, was: nb.status === "accepted" ? anatName(nb.anatomy) : "rejected", to: anatName(bit), next_to: key });
      return d;
    };
    let d: Cluster | null;
    if (e.lifted) {
      if (editChanged()) { toast("Accept, reject or go Back (esc) first: this finding has changes"); return; }
      back();
      d = run();
      const again = rv.decided.find((x) => x.key === key);
      markUnsaved(); refreshCand();
      if (again) openCluster(again); else { renderPanel(); fill3d(); drawAll(); }
    } else {
      d = run();
      afterDecision();
    }
    if (d) toast(`#${d.id} (${fmtMl(rv.ml(d))} mL) is now ${anatName(bit)}${nb.by && nb.by !== cfg.user ? `, over ${nb.by}'s decision` : ""} — esc, then u, undoes`);
  };
  /** Open the next (dir 1) or previous (-1) unset cluster in the list order, from position `from`. */
  const advance = (from: number, dir = 1) => {
    if (typeof tab !== "number") return;
    const rows = rowsOf(tab), N = rows.length;
    for (let k = 1; k <= N; k++) {
      const j = (((from + dir * k) % N) + N) % N;
      if (rows[j].status === "unset") { openCluster(rows[j]); return; }
    }
    const nextT = nextStep();
    toast(`Every ${anatName(tab)} finding is decided${nextT !== null ? ` — Next ( ] ): ${stepLabel(nextT)}` : ""}`);
  };
  const stepCluster = (dir: 1 | -1) => {
    if (tab === "decisions") { dStep(dir, edit?.c.key ?? null); return; }
    if (typeof tab !== "number") { toast("Open a model's tab first ( ] )"); return; }
    const rows = rowsOf(tab);
    const at = edit ? rows.findIndex((c) => c.key === edit!.c.key) : dir > 0 ? -1 : 0;
    advance(at, dir);
  };
  /** ↑ / ↓ on a model tab or the Decisions tab: open the row above / below the open finding,
   *  decided or not, the views jumping to it (Steve, 2026-12-26). With none open, ↓ opens the
   *  first row and ↑ the last. */
  const listStep = (dir: 1 | -1) => {
    const rows = tab === "decisions" ? dRows() : typeof tab === "number" ? rowsOf(tab) : [];
    if (!rows.length) { toast(tab === "decisions" ? "No decision is listed" : "No findings listed at this threshold"); return; }
    const at = edit ? rows.findIndex((c) => c.key === edit!.c.key) : -1;
    const j = at < 0 ? (dir > 0 ? 0 : rows.length - 1) : at + dir;
    if (j < 0 || j >= rows.length) { toast(j < 0 ? "That is the first in the list" : "That is the last in the list"); return; }
    openCluster(rows[j]);
  };
  /** ← / → : this model's threshold, a tenth of a decade per press on round values (… 0.2, 0.25,
   *  0.32, 0.4, 0.5, 0.63 …); a held key repeats at most every 70 ms. */
  let nudgeT = 0, nudgeLog: ReturnType<typeof setTimeout> | undefined;
  const nudgeThreshold = (dir: 1 | -1, repeat: boolean) => {
    if (typeof tab !== "number") { toast("← / → set a model's threshold: open that model's tab"); return; }
    const now = performance.now();
    if (repeat && now - nudgeT < 70) return;
    nudgeT = now;
    const bit = tab, m = st.slotOf(bit);
    const tenth = Math.log10(pLo(rv.thr[m])) * 10;          // within a code (1.2e-3 tenths) of the grid
    const to = (dir > 0 ? Math.floor(tenth + 0.005) + 1 : Math.ceil(tenth - 0.005) - 1) / 10;
    const code = Math.min(Math.max(codeOf(10 ** to), codeOf(SLIDER_LO_P)), sliderToCode(TICKS, TICKS, SLIDER_LO_P));
    if (code === rv.thr[m]) { toast(dir > 0 ? "The threshold is at its top" : "The threshold is at its bottom"); return; }
    rv.thr[m] = code;
    thrSlider.value = String(codeToSlider(code, TICKS, SLIDER_LO_P));
    $("thr-v").textContent = `p ≥ ${fmtP(pLo(code))}`;
    thrHeld = true;
    recompute();
    // one log entry (and one unsaved mark) per run of presses, as for a slider drag
    clearTimeout(nudgeLog);
    nudgeLog = setTimeout(() => {
      st.log("threshold", { anatomy: anatName(bit), code: rv.thr[m], p: pLo(rv.thr[m]), via: "keys" });
      st.dirty.add(bit); markUnsaved();
      thrReleased();
    }, 400);
  };
  const resetCluster = () => {
    const e = edit;
    if (!e || !e.lifted) { toast("Only a decided finding can be reset"); return; }
    endPaint();
    e.ce.close();
    rv.reset(e.c, e.lifted);
    toast(`#${e.c.id} is unset again — u undoes`);
    edit = null; brush = "none";
    afterDecision();
  };
  // a click on this model's probability that no cluster covers: a new cluster grown from there
  const openAdded = (ijk: Vec3i, ras: Vec3, fromView: Orientation | null) => {
    if (typeof tab !== "number") return;
    const bit = tab, m = st.slotOf(bit);
    const s = st.snapIn(m, ijk, 3);
    if (!s) {
      st.log("no-signal", { ijk, model: models[m].model });
      toast(`No ${anatName(bit)} model probability here — press b to paint a new ${anatName(bit)} finding here`);
      return;
    }
    if (!leaveEdit()) return;
    // below the threshold: start half a decade under its own level, then the slider sets it
    const code = s.code >= rv.thr[m] ? rv.thr[m] : Math.max(codeOf(SLIDER_LO_P), s.code - Math.round(SCALE / 2));
    // on the rim of a listed finding (its basin, below the threshold): open that finding, with its
    // local threshold lowered to take the click in
    const hit = rv.unsetBasinAt(m, st.index(...s.seed), code);
    if (hit) {
      openCluster(hit, { focusView: fromView });
      if (edit && edit.c.key === hit.key && edit.ce.setThreshold(code)) {
        extSlider.value = String(codeToSlider(edit.ce.code, TICKS, SLIDER_LO_P));
        editStamp++; renderEdit(); fill3d(); drawAll();
        toast(`That is the rim of this finding: its local threshold is now p ≥ ${fmtP(pLo(edit.ce.code))}`);
      }
      return;
    }
    const c = addedCluster(st, m, bit, s.seed, s.code, code);
    const ce = new ClusterEdit(st, c, null, rv.grower(c));
    ce.initGrow(code);
    edit = { ce, c, lifted: null, bit, ras, openedT: st.clock(), conf: null };
    labels.previewColor = anatColor(bit); labels.writePalette();
    extSlider.value = String(codeToSlider(ce.code, TICKS, SLIDER_LO_P));
    editStamp++;
    jumpTo(ras, fromView ? ORIENTS.filter((o) => o !== fromView) : ORIENTS);
    recenter(ras, fromView ?? undefined);
    st.log("added", { seed: s.seed, code, p: pLo(code), peak: s.code });
    renderModelPane(); renderEdit(); fill3d(); drawAll();
  };
  /** b with nothing open: a new cluster painted from scratch, in this tab's class. */
  const openPaint = () => {
    if (typeof tab !== "number") { toast("Open a model's tab first: painting adds a finding to that class"); return false; }
    let at = lastClick;
    if (!at) {
      const [w, h] = cssWH("axial");
      const ras = slice.viewToRas("axial", off.axial, 0.5, 0.5, w / h);
      at = { ijk: rasToIjk(ras), ras };
    }
    const c = addedCluster(st, -1, tab, at.ijk, 0, 0);
    edit = { ce: new ClusterEdit(st, c, null), c, lifted: null, bit: tab, ras: at.ras, openedT: st.clock(), conf: null };
    labels.previewColor = anatColor(tab); labels.writePalette();
    editStamp++;
    st.log("paint-new", { ijk: at.ijk });
    return true;
  };
  const setBrush = (b: typeof brush) => {
    endPaint();
    if (b !== "none" && mosaic) { setMosaic(null); toast("Mosaic off: paint and erase work in the slice views"); }
    if (b !== "none" && !edit && !openPaint()) return;
    if (b !== "none") rulerMode = false;
    brush = b;
    st.log("brush", { brush: b, sphere });
    renderEdit(); drawAll();
  };
  const setSphere = (on: boolean) => {
    sphere = on;
    try { localStorage.setItem("lnqa.sphere", on ? "1" : "0"); } catch { /* storage blocked */ }
    st.log("brush-shape", { sphere: on });
    renderEdit(); if (brushHover) drawOverlay(brushHover.o);
  };
  // one regrow at a time, always with the slider's LATEST value (a drag never queues up stale grows)
  let extScheduled = false;
  extSlider.addEventListener("input", () => {
    if (extScheduled) return;
    extScheduled = true;
    setTimeout(() => { extScheduled = false; applyExtent(); }, 0);
  });
  const applyExtent = () => {
    const e = edit;
    if (!e) return;
    if (e.ce.setThreshold(sliderToCode(+extSlider.value, TICKS, SLIDER_LO_P))) { editStamp++; fill3d(); renderEdit(); drawAll(); }
  };
  extSlider.addEventListener("change", () => { if (edit) st.log("extent", { key: edit.c.key, code: edit.ce.code, p: pLo(edit.ce.code) }); extSlider.blur(); });

  const undo = () => {
    endPaint();
    if (edit) {
      if (edit.ce.undo()) {
        editStamp++;
        if (edit.ce.m >= 0 && !edit.ce.locked) extSlider.value = String(codeToSlider(edit.ce.code, TICKS, SLIDER_LO_P));
        toast("undone (in this finding)"); renderEdit(); fill3d(); drawAll();
      } else toast("Nothing to undo in this finding — esc goes back");
      return;
    }
    const lab = st.undoLast();
    if (!lab) { toast("nothing to undo"); return; }
    toast(`undone: ${lab}`);
    afterDecision();
  };

  // ── clicks ───────────────────────────────────────────────────────────────────
  const handleClick = (o: Orientation | null, ijk: Vec3i, ras: Vec3) => {
    if (!st.inside(...ijk)) return;
    const i = st.index(...ijk);
    lastClick = { ijk, ras };
    st.log("click", { view: o, ijk, tab: typeof tab === "number" ? anatName(tab) : tab, editing: !!edit });
    if (tab === "ct") { jumpTo(ras, o ? ORIENTS.filter((x) => x !== o) : ORIENTS); recenter(ras, o ?? undefined); drawAll(); return; }
    if (edit && (st.seg[i] & PREVIEW)) return;              // inside the cluster being edited
    if (typeof tab === "number" && rv.unset(st.slotOf(tab)).pending && !(st.seg[i] & DECIDED)) {
      toast("Still separating touching findings — a moment");
      jumpTo(ras, o ? ORIENTS.filter((x) => x !== o) : ORIENTS); recenter(ras, o ?? undefined); drawAll();
      return;
    }
    const c = rv.clusterAt(i, slotNow());
    if (c) { openCluster(c, { focusView: o }); return; }
    if (typeof tab === "number") { openAdded(ijk, ras, o); return; }
    jumpTo(ras, o ? ORIENTS.filter((x) => x !== o) : ORIENTS); recenter(ras, o ?? undefined); drawAll();
  };

  // ── Finish ───────────────────────────────────────────────────────────────────
  const renderFinish = () => {
    const body = $("sum-body");
    body.innerHTML = `<tr><td></td><td class="muted">✓ accepted</td><td class="muted">✗</td><td class="muted">unset</td><td class="muted">done</td></tr>`;
    for (const bit of modelTabs) {
      const acc = rv.decided.filter((c) => c.status === "accepted" && c.anatomy === bit);
      const rej = rv.decided.filter((c) => c.status === "rejected" && c.anatomy === bit);
      const pg = rv.progress(bit);
      const ml = acc.reduce((s, c) => s + rv.ml(c), 0);
      const tr = document.createElement("tr");
      tr.innerHTML = `<td style="white-space:nowrap"><span class="sw" style="background:${hex(anatColor(bit))}"></span> ${short(anatName(bit))}</td>
        <td style="white-space:nowrap">${acc.length}${acc.length ? ` <span class="muted">(${fmtMl(ml)} mL)</span>` : ""}</td><td>${rej.length}</td>
        <td>${pg.unset ? `<span class="warn">${pg.unset}</span>` : "0"}</td>
        <td>${complete[bit] ? '<span class="st-acc">✓</span>' : pg.unset ? "—" : `<button data-c="${bit}">mark</button>`}</td>`;
      tr.onclick = (ev) => { if (!(ev.target as HTMLElement).closest("button")) setTab(bit); };
      body.appendChild(tr);
    }
    body.querySelectorAll<HTMLButtonElement>("button[data-c]").forEach((b) => b.onclick = () => setComplete(+b.dataset.c!, true));
    ($("b-all-complete") as HTMLButtonElement).disabled = modelTabs.every((b) => complete[b] || rv.progress(b).unset > 0 || rv.progress(b).pending);
  };
  const setComplete = (bit: number, on: boolean) => {
    if (on && rv.progress(bit).pending) { toast(`${anatName(bit)}: still separating touching findings — a moment`); return; }
    if (on && rv.progress(bit).unset > 0) { toast(`${anatName(bit)} still has unset findings`); return; }
    complete[bit] = on; st.dirty.add(bit);
    st.log("complete", { anatomy: anatName(bit), value: on });
    markUnsaved(); renderPanel();
  };
  $("b-all-complete").onclick = () => { for (const b of modelTabs) if (!complete[b] && !rv.progress(b).pending && rv.progress(b).unset === 0) setComplete(b, true); };
  $("b-complete").onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); if (typeof tab === "number") setComplete(tab, !complete[tab]); };
  $("b-accept-rest").onclick = (ev) => {
    (ev.currentTarget as HTMLElement).blur();
    if (typeof tab !== "number") return;
    const m = st.slotOf(tab), k = rv.unset(m).list.length;
    if (!k || !leaveEdit()) return;
    // no confirmation (Steve, 2026-12-27): one u undoes them all
    rv.acceptAll(m);
    toast(`${k} ${anatName(tab)} finding${k > 1 ? "s" : ""} accepted at p ≥ ${fmtP(pLo(rv.thr[m]))} — u undoes them all`);
    afterDecision();
  };
  $("b-next").onclick = (ev) => {
    (ev.currentTarget as HTMLElement).blur();
    if (nextStep() !== null) stepTab(1);            // (a model's tab is its bit: 0 is a step)
    else if (canWrite) void save(true);
    else location.href = nextCaseUrl();
  };
  $("b-decisions").onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setTab("decisions"); };
  /** [ / ]: the previous / next step (from the Decisions tab: ] Finish, [ the last model). */
  const stepTab = (d: 1 | -1) => {
    if (tab === "decisions") { setTab(d > 0 ? "finish" : modelTabs[modelTabs.length - 1]); return; }
    const k = steps.indexOf(tab);
    setTab(steps[Math.max(0, Math.min(steps.length - 1, k + d))]);
  };

  // ── space: all overlays off/on (see the CT itself while judging a cluster's extent) ──
  /** Fill + outline, or outline only (o); none while the overlays are hidden. */
  const applyOverlayStyle = () => {
    for (const r of [slice, ms]) {
      r.setOverlayOpacity(overlaysHidden || outlineMode ? 0 : fillOpacity);
      r.setOutlineOpacity(overlaysHidden ? 0 : 1);
    }
    $("st-fill").classList.toggle("on", !outlineMode);
    $("st-outline").classList.toggle("on", outlineMode);
  };
  const setOutlineMode = (on: boolean) => {
    outlineMode = on;
    try { localStorage.setItem("lnqa.outline", on ? "1" : "0"); } catch { /* storage blocked */ }
    st.log("style", { outline: on });
    applyOverlayStyle(); drawAll();
  };
  const toggleOverlays = () => {
    overlaysHidden = !overlaysHidden;
    applyOverlayStyle();
    document.body.classList.toggle("overlays-hidden", overlaysHidden);
    st.log("overlays", { hidden: overlaysHidden });
    drawAll();
  };

  // ── data probe: what is at the voxel under the mouse ─────────────────────────
  let probeView: Orientation | null = null;
  const updateProbe = (o: Orientation, u: number, v: number) => {
    if (probeView && probeView !== o) $("p-" + probeView).style.display = "none";
    probeView = o;
    const el = $("p-" + o);
    const html = probeHtml(ijkAt(o, u, v));
    if (!html) { el.style.display = "none"; return; }
    el.innerHTML = html;
    el.style.display = "block";
  };
  /** What is at a voxel: HU, the finding there, every model's probability (null: outside the CT). */
  const probeHtml = (ijk: Vec3i): string | null => {
    if (!st.inside(...ijk)) return null;
    const i = st.index(...ijk), val = st.seg[i];
    let what = '<span class="dim">not in a finding</span>';
    if (val & PREVIEW && edit) what = `<span class="lab">the finding being edited</span>`;
    else if (val & DECIDED) {
      const c = rv.clusterAt(i, -1);
      what = val & REJ ? `<span class="lab" style="color:#ff8a90">rejected${c ? ` #${c.id}` : ""}</span> <span class="dim">(false positive)</span>`
        : `<span class="lab" style="color:${hex(brighter(anatColor(c?.anatomy ?? 0)))}">${c ? `#${c.id} ` : ""}accepted ${c ? short(anatName(c.anatomy)) : ""}</span>`;
    } else if (val & CAND && typeof tab === "number") {
      const c = rv.clusterAt(i, slotNow());
      what = `<span class="lab" style="color:${hex(brighter(anatColor(tab)))}">unset ${short(anatName(tab))} finding</span>${c ? ` <span class="dim">${fmtMl(rv.ml(c))} mL — click to open</span>` : ""}`;
    }
    const probs = models.map((md, slot) => ({ md, code: st.sparse[slot].get(i) })).filter((x) => x.code > 0)
      .sort((a, b) => b.code - a.code)
      .map((x) => `${short(x.md.anatomy)} ${fmtP(pLo(x.code))}`);
    const an = anat ? anatomyAt(anat, i) : null;
    const anLine = an && (an.name || an.region) ? `<span class="dim">anatomy</span> ${an.name ? escHtml(an.name) : '<span class="dim">—</span>'}` +
      `${an.region ? ` <span class="dim">· ${escHtml(an.region)} region</span>` : ""}\n` : "";
    return `<span class="dim">ijk</span> ${ijk.join(", ")}  <span class="dim">HU</span> ${Math.round(halfToFloat(ctHalf[i]))}\n` +
      (tab === "ct" ? "" : `${what}\n`) + anLine +
      `<span class="dim">p</span> ${probs.length ? probs.join(" · ") : `<span class="dim">&lt; ${fmtP(SLIDER_LO_P)} for every model</span>`}`;
  };

  // ── view interaction ────────────────────────────────────────────────────────
  const sliceIx = new SliceInteractor({ ijkToRAS, rasLo, rasHi });
  const step = (o: Orientation, k: number) => {
    for (let j = 0; j < Math.abs(k); j++) off[o] = sliceIx.wheel(o, off[o], k > 0);
    snapPlane(o);
    drawAll();
  };
  let painting: Orientation | null = null;
  let lastDab: Vec3i | null = null;
  /** The last stroke that was a plain click (the first click of a double-click in paint mode: the
   *  double-click takes its dab back). */
  let clickStroke: { t: number; steps: number } | null = null;
  /** Mouse position over a view while a brush is active: the overlay draws the exact footprint. */
  let brushHover: { o: Orientation; ijk: Vec3i } | null = null;
  const brushMm = () => +($("brush") as HTMLInputElement).value;
  const ijkAt = (o: Orientation, u: number, v: number) => { const [w, h] = cssWH(o); return rasToIjk(slice.viewToRas(o, off[o], u, v, w / h)); };
  const rasAt = (o: Orientation, u: number, v: number) => { const [w, h] = cssWH(o); return slice.viewToRas(o, off[o], u, v, w / h); };
  const paintAt = (o: Orientation, u: number, v: number) => {
    if (!edit) return;
    const ijk = ijkAt(o, u, v);
    brushHover = { o, ijk };
    if (!st.inside(...ijk)) return;
    const r = brushMm(), axis = NORMAL_AXIS[o];
    // fill the gap since the last dab so a fast stroke stays continuous
    const steps: Vec3i[] = [];
    if (lastDab && lastDab[axis] === ijk[axis]) {
      const d = [0, 1, 2].map((a) => (ijk[a] - lastDab![a]) * st.spacing[a]);
      const k = Math.ceil(Math.hypot(d[0], d[1], d[2]) / Math.max(0.5, r / 2));
      for (let j = 1; j < k; j++) steps.push([0, 1, 2].map((a) => Math.round(lastDab![a] + (ijk[a] - lastDab![a]) * j / k)) as Vec3i);
    }
    steps.push(ijk);
    const fresh = !edit.c.voxels.length && !edit.ce.edited;
    for (const p of steps) edit.ce.dab(st.brushVoxels(p, r, axis, sphere), brush === "erase");
    // a cluster painted from scratch is centred where it is painted
    if (fresh && edit.ce.edited) edit.ras = ijkToRas(ijk);
    lastDab = ijk;
    editStamp++;
    drawAll();
  };
  /** End the open paint/erase stroke (one step of the cluster's own undo), wherever it is: the
   *  button came up, Esc, a decision, or a pointer-up the page never saw. */
  const endPaint = () => {
    if (!painting) return;
    const view = painting;
    edit?.ce.endStroke();
    st.log(brush === "none" ? "stroke" : brush, { view, radius_mm: brushMm(), sphere });
    painting = null; lastDab = null;
    document.body.classList.remove("painting");
    editStamp++;
    markUnsaved(); renderEdit(); fill3d(); drawAll();
  };
  const drawBrush = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    if (!brushHover || brushHover.o !== o || brush === "none" || !edit) return;
    const axis = NORMAL_AXIS[o], r = brushMm();
    const a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
    const r1 = Math.ceil(r / st.spacing[a1]), r2 = Math.ceil(r / st.spacing[a2]);
    const inside = (d1: number, d2: number) => Math.hypot(d1 * st.spacing[a1], d2 * st.spacing[a2]) <= r;
    const c = brushHover.ijk;
    const toScreen = (d1: number, d2: number) => {
      const p = [...c] as number[];
      p[a1] += d1; p[a2] += d2;
      const qq = slice.rasToView(o, off[o], ijkToRas(p), W / H);
      return [qq.u * W, qq.v * H];
    };
    // outline of the voxel footprint on this slice: every voxel edge between an inside and an outside voxel
    ctx.beginPath();
    for (let d2 = -r2 - 1; d2 <= r2 + 1; d2++) for (let d1 = -r1 - 1; d1 <= r1 + 1; d1++) {
      if (!inside(d1, d2)) continue;
      if (!inside(d1 - 1, d2)) { const [x0, y0] = toScreen(d1 - 0.5, d2 - 0.5), [x1, y1] = toScreen(d1 - 0.5, d2 + 0.5); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); }
      if (!inside(d1 + 1, d2)) { const [x0, y0] = toScreen(d1 + 0.5, d2 - 0.5), [x1, y1] = toScreen(d1 + 0.5, d2 + 0.5); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); }
      if (!inside(d1, d2 - 1)) { const [x0, y0] = toScreen(d1 - 0.5, d2 - 0.5), [x1, y1] = toScreen(d1 + 0.5, d2 - 0.5); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); }
      if (!inside(d1, d2 + 1)) { const [x0, y0] = toScreen(d1 - 0.5, d2 + 0.5), [x1, y1] = toScreen(d1 + 0.5, d2 + 0.5); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); }
    }
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = brush === "erase" ? "#ff6b74" : hex(brighter(anatColor(edit.bit)));
    ctx.setLineDash(brush === "erase" ? [3, 2] : sphere ? [6, 2] : []);
    ctx.stroke();
    ctx.setLineDash([]);
  };
  const setActive = (o: Orientation) => {
    activeView = o;
    for (const x of ORIENTS) $("cell-" + x).classList.toggle("active", x === o);
  };

  // ── maximize: double-click a view (the 3D view too) to fill the view area; again to restore ──
  const setMax = (o: Orientation | null) => {
    const was = maxView;
    if (max3d) setMax3d(false);
    maxView = o;
    $("views").classList.toggle("maxed", !!o);
    for (const x of ORIENTS) $("cell-" + x).classList.toggle("max", x === o);
    if (o) setActive(o);
    // views that were hidden kept their old frame: put them back on the shared centre and scale
    if (!o && was && linkZoom && !isWhole()) syncFrom(was);
    st.log("maximize", { view: o ?? was, on: !!o });
    updateZoomBtn(); drawAll();
  };
  const setMax3d = (on: boolean) => {
    if (max3d === on) return;
    if (on && maxView) setMax(null);
    max3d = on;
    $("views").classList.toggle("max3d", on);
    st.log("maximize", { view: "3d", on });
    drawAll();
  };

  // ── the mosaic: every finding of the list side by side (Steve, 2026-12-27) ────────────────────
  // One tile per row of the list (a model's findings, or the Decisions tab's), in the list's order,
  // each on its finding's peak, all at one scale. Pan, zoom and scroll in any tile move every tile
  // the same way, each relative to its own finding. It stays while the global threshold is dragged
  // (the tiles keep their places meanwhile), so the readers see the outlines grow, shrink, merge and
  // vanish side by side: which findings need a threshold of their own, which are false positives.
  // A click opens a finding (the editor, under the list); a double-click opens it in the views.
  const MOS_MIN = 150, MOS_MAX = 440, MOS_GAP = 4, MOS_TILES = 400;
  interface Tile { key: string; c: Cluster; rank: number; el: HTMLDivElement; g: HTMLCanvasElement; o: HTMLCanvasElement;
    ctx: GPUCanvasContext; label: HTMLSpanElement; probe: HTMLDivElement; detach: () => void }
  const tiles = new Map<string, Tile>();
  let tileOrder: string[] = [];
  /** The global threshold is being dragged (or nudged): the tiles keep their places until it stops. */
  let thrHeld = false;
  let revealed: string | null = null;
  const mosBox = $("mosaic"), mosGrid = $("mos-grid");
  const volC: Vec3 = [(rasLo[0] + rasHi[0]) / 2, (rasLo[1] + rasHi[1]) / 2, (rasLo[2] + rasHi[2]) / 2];
  /** A step "forward" along a view's normal (Slicer's: +S, +A, -R), in voxels of its ijk axis. */
  const fwdDk = (o: Orientation) => { const a = NORMAL_AXIS[o], sg = Math.sign(m4[a * 4 + a]) || 1; return o === "sagittal" ? -sg : sg; };
  const mosaicRows = (): Cluster[] => tab === "decisions" ? dRows() : typeof tab === "number" ? rowsOf(tab) : [];
  /** Run fn with ms showing a tile: its plane through the finding's peak (moved by the shared
   *  slice), centred on the peak plus the shared pan. ms keeps only the shared, relative view. */
  const withTile = <T>(c: Cluster, fn: (k: number, off01: number) => T): T => {
    const o = mosaic!, a = NORMAL_AXIS[o];
    const ijk = [...st.ijkOf(c.peakIdx)];
    ijk[a] = Math.max(0, Math.min(st.dims[a] - 1, ijk[a] + mosK));
    const ras = ijkToRas(ijk), rel = ms.getViewState()[o], b = ms.basisOf(o);
    const d = [ras[0] - volC[0], ras[1] - volC[1], ras[2] - volC[2]];
    ms.setViewState({ [o]: { panU: rel.panU + dot(d, b.uDir), panV: rel.panV + dot(d, b.vDir), zoom: rel.zoom } });
    try { return fn(ijk[a], ms.offset01Along(o, ras)); } finally { ms.setViewState({ [o]: rel }); }
  };
  /** The first field of view: about twice the larger findings' size (48-140 mm). */
  const initialFov = () => {
    const ext = mosaicRows().map((c) => Math.max(...[0, 1, 2].map((a) => (c.hi[a] - c.lo[a] + 1) * st.spacing[a]))).sort((a, b) => a - b);
    return Math.max(48, Math.min(140, 2 * (ext.length ? ext[Math.floor(ext.length * 0.75)] : 30)));
  };
  /** The biggest square tiles that fit them all; past MOS_MIN the mosaic scrolls. */
  const layoutMosaic = (n: number) => {
    const W = mosBox.clientWidth - 8, H = mosBox.clientHeight - 8;
    let cols = 0, side = 0;
    for (let c = 1; c <= Math.max(1, n); c++) {
      const s = Math.min(MOS_MAX, Math.floor((W - MOS_GAP * (c - 1)) / c));
      if (s < MOS_MIN) break;
      const rows = Math.ceil(n / c);
      if (rows * s + (rows - 1) * MOS_GAP <= H) { cols = c; side = s; break; }
    }
    if (!cols) { cols = Math.max(1, Math.floor((W + MOS_GAP) / (MOS_MIN + MOS_GAP))); side = Math.floor((W - MOS_GAP * (cols - 1)) / cols); }
    mosGrid.style.gridTemplateColumns = `repeat(${cols}, ${side}px)`;
    mosGrid.style.gridAutoRows = `${side}px`;
  };
  const clearTiles = () => { for (const t of tiles.values()) { t.detach(); t.el.remove(); } tiles.clear(); tileOrder = []; revealed = null; };
  let swallowTileUp = false;
  const openFromTile = (t: Tile, leave: boolean) => {
    if (!mosaic) return;
    const c = t.c;
    if (!edit || edit.c.key !== c.key) openCluster(c);
    if (leave) { setMosaic(null); st.log("mosaic-open", { key: c.key, id: c.id }); }
  };
  const makeTile = (c: Cluster): Tile => {
    const o = mosaic!;
    const el = document.createElement("div");
    el.className = "tile"; el.dataset.key = c.key;
    const g = document.createElement("canvas"), ovc = document.createElement("canvas");
    ovc.className = "ov";
    const label = document.createElement("span"); label.className = "tl";
    const probe = document.createElement("div"); probe.className = "probe";
    el.append(g, ovc, label, probe);
    const ctx = g.getContext("webgpu") as GPUCanvasContext;
    ctx.configure({ device: dev, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
    const t: Tile = { key: c.key, c, rank: 0, el, g, o: ovc, ctx, label, probe, detach: () => {} };
    // the views' gestures, on the SHARED view: wheel / left-drag scroll, ctrl+wheel and right-drag
    // zoom, shift- or middle-drag pan
    const ctl = attachSliceControls(ovc, {
      orient: o,
      getSlice: () => ms,
      step: (fwd) => { const lim = st.dims[NORMAL_AXIS[o]]; mosK = Math.max(-lim, Math.min(lim, mosK + (fwd ? 1 : -1) * fwdDk(o))); },
      scrollMmPerPx: SCROLL_MM_PER_PX, stepMm: () => st.spacing[NORMAL_AXIS[o]],
      redraw: () => drawAll(),
      hooks: { onDoubleClick: () => { swallowTileUp = true; openFromTile(t, true); return true; } },
    });
    t.detach = ctl.detach;
    guardDrag(ovc);
    let down: { x: number; y: number; t: number } | null = null;
    ovc.addEventListener("pointerdown", (e) => { if (e.button === 0 && !e.shiftKey && !e.metaKey && !e.ctrlKey) down = { x: e.clientX, y: e.clientY, t: performance.now() }; });
    ovc.addEventListener("pointerup", (e) => {
      const d = down; down = null;
      if (swallowTileUp) { swallowTileUp = false; return; }
      if (!d || e.button !== 0 || Math.hypot(e.clientX - d.x, e.clientY - d.y) > 4 || performance.now() - d.t > 600) return;
      openFromTile(t, false);
    });
    ovc.addEventListener("pointermove", (e) => {
      if (!mosaic || e.buttons) return;
      const r = ovc.getBoundingClientRect();
      const u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
      const ijk = withTile(t.c, (_k, off01) => rasToIjk(ms.viewToRas(o, off01, u, v, r.width / r.height)));
      const html = probeHtml(ijk);
      probe.style.display = html ? "block" : "none";
      if (html) probe.innerHTML = html;
    });
    ovc.addEventListener("pointerleave", () => { probe.style.display = "none"; });
    return t;
  };
  /** The tiles for the list as it is now: new ones made, gone ones dropped, labels and states. */
  const syncTiles = () => {
    if (!mosaic) return;
    const rows = mosaicRows().slice(0, MOS_TILES);
    const byKey = new Map(rows.map((c, j) => [c.key, { c, rank: j + 1 }]));
    let order = rows.map((c) => c.key);
    if (thrHeld) {
      // dragging: the tiles still listed keep their places; new ones go at the end
      const kept = tileOrder.filter((k) => byKey.has(k)), had = new Set(kept);
      order = [...kept, ...order.filter((k) => !had.has(k))];
    }
    for (const [k, t] of tiles) if (!byKey.has(k)) { t.detach(); t.el.remove(); tiles.delete(k); }
    order.forEach((k, j) => {
      const { c, rank } = byKey.get(k)!;
      let t = tiles.get(k);
      if (!t) { t = makeTile(c); tiles.set(k, t); }
      t.c = c; t.rank = rank;
      if (mosGrid.children[j] !== t.el) mosGrid.insertBefore(t.el, mosGrid.children[j] ?? null);
      const bit = typeof tab === "number" ? tab : c.anatomy;
      const chip = tab === "decisions" ? decisionText(c.status, c.anatomy, c.model) : chipOf(c, bit);
      const html = `<b>${rank}</b>${c.id ? ` #${c.id}` : ""} ${chip} · ${fmtMl(rv.ml(c))} mL · p ${fmtP(pLo(c.peak))}`;
      if (t.label.innerHTML !== html) t.label.innerHTML = html;
      t.el.classList.toggle("acc", c.status === "accepted");
      t.el.classList.toggle("rej", c.status === "rejected");
      t.el.classList.toggle("cur", !!edit && edit.c.key === k);
      t.el.title = `${rank}${c.id ? ` · #${c.id}` : ""} · ${fmtMl(rv.ml(c))} mL · peak p ${fmtP(pLo(c.peak))} — click: open · double-click: open in the views`;
    });
    tileOrder = order;
    layoutMosaic(order.length);
    const empty = $("mos-empty");
    empty.style.display = order.length ? "none" : "block";
    if (!order.length) empty.textContent = tab === "decisions" ? "No decision is listed." : "No findings at this threshold: lower the global threshold to see more.";
    // the open finding's tile in view (once per finding opened)
    const ek = edit?.c.key ?? null;
    if (ek !== revealed) { revealed = ek; if (ek) tiles.get(ek)?.el.scrollIntoView({ block: "nearest" }); }
  };
  /** One tile: the CT and the labels (gpu), and its outlines. */
  const drawTile = (t: Tile, gpuToo = true) => {
    if (!mosaic) return;
    const o = mosaic, a = NORMAL_AXIS[o];
    fit(t.g);
    const W = t.g.width, H = t.g.height;
    withTile(t.c, (k, off01) => {
      if (gpuToo) {
        ms.setPlane(o, off01);
        ms.renderToView(t.ctx.getCurrentTexture().createView({ format: srgb }), W, H);
      }
      const c = t.o;
      if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
      const ctx = c.getContext("2d")!;
      ctx.clearRect(0, 0, W, H);
      if (overlaysHidden) return;
      const toScreen = (p: Vec3) => { const q = ms.rasToView(o, off01, p, W / H); return [q.u * W, q.v * H]; };
      // the voxels this tile shows
      const p0 = rasToIjkF(ms.viewToRas(o, off01, 0, 0, W / H)), p1 = rasToIjkF(ms.viewToRas(o, off01, 1, 1, W / H));
      const lo = [0, 1, 2].map((x) => Math.max(0, Math.floor(Math.min(p0[x], p1[x])) - 1));
      const hi = [0, 1, 2].map((x) => Math.min(st.dims[x] - 1, Math.ceil(Math.max(p0[x], p1[x])) + 1));
      lo[a] = hi[a] = k;
      const dpr = W / Math.max(1, c.clientWidth);
      const stroke = (path: Path2D, w: number, col: string) => {
        ctx.lineWidth = (w + 1.6) * dpr; ctx.strokeStyle = "rgba(0,0,0,0.65)"; ctx.stroke(path);
        ctx.lineWidth = w * dpr; ctx.strokeStyle = col; ctx.stroke(path);
      };
      ctx.save();
      ctx.lineJoin = "round";
      // the model's other unset findings: thin, in its colour
      if (typeof tab === "number") {
        const cand = loopsIn(a, k, lo, hi, (v) => (v & CAND) !== 0);
        if (cand.loops.length) stroke(pathWith(cand, toScreen), 1.2, hex(anatColor(tab)));
      }
      const open = edit && edit.c.key === t.key;
      if (open) {
        // open in the editor: its extent, as marching ants (the local threshold moves them)
        const ants = loopsIn(a, k, lo, hi, (v) => (v & PREVIEW) !== 0);
        if (ants.loops.length) {
          const path = pathWith(ants, toScreen);
          ctx.lineJoin = "miter"; ctx.lineWidth = 1.75 * dpr; ctx.strokeStyle = "#000"; ctx.stroke(path);
          ctx.setLineDash([5 * dpr, 5 * dpr]); ctx.lineDashOffset = -antsPhase * dpr; ctx.strokeStyle = "#fff"; ctx.stroke(path);
          ctx.setLineDash([]);
          if (!antsTimer) antsTimer = setInterval(tickAnts, 80);
        }
      } else {
        // this tile's finding: its own voxels, bolder
        const own = clusterLoops(t.c, a, k, lo, hi);
        const col = t.c.status === "rejected" ? "#ff6b74" : hex(brighter(anatColor(t.c.status === "accepted" ? t.c.anatomy : typeof tab === "number" ? tab : t.c.anatomy)));
        if (own.loops.length) stroke(pathWith(own, toScreen), 2.2, col);
      }
      ctx.restore();
    });
  };
  /** Loops of one cluster's own voxels on slice k across axis a, over a box. */
  const clusterLoops = (c: Cluster, a: 0 | 1 | 2, k: number, lo: number[], hi: number[]): Loops => {
    const a1 = ((a + 1) % 3) as 0 | 1 | 2, a2 = ((a + 2) % 3) as 0 | 1 | 2;
    const w = hi[a1] - lo[a1] + 1, h = hi[a2] - lo[a2] + 1;
    const res: Loops = { key: null, k, a, a1, a2, lo1: lo[a1], lo2: lo[a2], loops: [] };
    if (k < c.lo[a] || k > c.hi[a] || w <= 0 || h <= 0) return res;
    const [dx, dy] = st.dims, sv = dx * dy, mask = new Uint8Array(w * h), p = [0, 0, 0];
    let any = false;
    for (let j = 0; j < c.voxels.length; j++) {
      const i = c.voxels[j], z = Math.floor(i / sv), r = i - z * sv, y = Math.floor(r / dx);
      p[0] = r - y * dx; p[1] = y; p[2] = z;
      if (p[a] !== k) continue;
      const u = p[a1] - lo[a1], v = p[a2] - lo[a2];
      if (u >= 0 && u < w && v >= 0 && v < h) { mask[v * w + u] = 1; any = true; }
    }
    if (any) res.loops = maskLoops(mask, w, h);
    return res;
  };
  /** Draw the tiles in view (the mosaic scrolls when they do not all fit). */
  const renderMosaic = () => {
    const top = mosBox.scrollTop, bottom = top + mosBox.clientHeight;
    for (const t of tiles.values()) {
      const y0 = t.el.offsetTop, y1 = y0 + t.el.offsetHeight;
      if (y1 >= top && y0 <= bottom) drawTile(t);
    }
  };
  mosBox.addEventListener("scroll", () => drawAll(), { passive: true });
  const setMosaic = (o: Orientation | null) => {
    if (o && typeof tab !== "number" && tab !== "decisions") { toast("The mosaic shows a list: a model's findings (steps 2–5) or the decisions"); return; }
    const was = mosaic;
    if (was === o) return;
    if (was) mosFovMm = ms.spanMmFor(was) / ms.getViewState()[was].zoom;
    clearTiles();
    mosaic = o;
    if (o) {
      if (rulerMode) setRulerMode(false);
      if (brush !== "none") setBrush("none");
      if (!mosFovMm) mosFovMm = initialFov();
      mosK = 0;
      ms.setViewState({ [o]: { panU: 0, panV: 0, zoom: ms.spanMmFor(o) / mosFovMm } });
    }
    document.body.classList.toggle("mosaic", !!o);
    for (const b of document.querySelectorAll<HTMLButtonElement>("button[data-mosaic]")) b.classList.toggle("on", b.dataset.mosaic === o);
    st.log("mosaic", { orient: o, fov_mm: o ? +mosFovMm.toFixed(1) : null });
    syncTiles(); drawAll();
  };
  for (const b of document.querySelectorAll<HTMLButtonElement>("button[data-mosaic]")) {
    b.onclick = () => { b.blur(); const o = b.dataset.mosaic as Orientation; setMosaic(mosaic === o ? null : o); };
  }

  // ── rulers: the list, and the edits ──────────────────────────────────────────
  const ABBR: Record<Orientation, string> = { axial: "ax", coronal: "cor", sagittal: "sag" };
  const rulersChanged = () => { rulersDirty = true; markUnsaved(); renderRulers(); drawAll(); };
  const r2 = (p: Vec3) => p.map((x) => +x.toFixed(2)) as Vec3;
  const renderRulers = () => {
    $("ruler-count").textContent = rulers.length ? `${rulers.length}` : "none";
    const body = $("ruler-body");
    body.innerHTML = "";
    if (!rulers.length) {
      body.innerHTML = `<tr><td class="muted" style="border:0">Press <kbd>c</kbd> (or Ruler) and drag across a node in any view.</td></tr>`;
      return;
    }
    for (const r of rulers) {
      const tr = document.createElement("tr");
      tr.classList.toggle("cur", r.n === rulerSel);
      const mid = [0, 1, 2].map((a) => (r.p1[a] + r.p2[a]) / 2) as Vec3;
      const k = rasToIjk(mid)[NORMAL_AXIS[r.plane]] + 1;
      tr.title = "click: go to this ruler";
      tr.innerHTML = `<td class="muted">${r.n}</td><td class="rname"></td><td style="text-align:right">${rulerLen(r.p1, r.p2).toFixed(1)} mm</td>
        <td class="muted">${ABBR[r.plane]} ${k}</td>
        <td style="text-align:right"><button data-ren title="name this ruler">rename</button> <button data-del title="delete this ruler">×</button></td>`;
      const nameCell = tr.querySelector(".rname") as HTMLElement;
      if (r.name) nameCell.textContent = r.name;                 // the annotator's text: never as HTML
      else { nameCell.textContent = "unnamed"; nameCell.classList.add("muted"); }
      tr.onclick = (ev) => { if (!(ev.target as HTMLElement).closest("button,input")) gotoRuler(r.n); };
      (tr.querySelector("button[data-ren]") as HTMLButtonElement).onclick = () => startRename(r.n, nameCell);
      (tr.querySelector("button[data-del]") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); deleteRuler(r.n); };
      body.appendChild(tr);
    }
  };
  const startRename = (k: number, cell: HTMLElement) => {
    const r = rulers.find((x) => x.n === k);
    if (!r) return;
    const inp = document.createElement("input");
    inp.type = "text"; inp.value = r.name; inp.maxLength = 60; inp.placeholder = "name (optional)"; inp.className = "rname-in";
    cell.textContent = ""; cell.classList.remove("muted"); cell.appendChild(inp);
    inp.focus(); inp.select();
    let done = false;
    const finish = (keep: boolean) => {
      if (done) return;
      done = true;
      const v = inp.value.trim().slice(0, 60);
      if (keep && v !== r.name) { r.name = v; st.log("ruler-rename", { n: k, name: v }); rulersChanged(); }
      else { renderRulers(); drawAll(); }
    };
    // its own keys: Enter keeps, Esc reverts, and nothing reaches the app's shortcuts meanwhile
    inp.addEventListener("keydown", (ev) => {
      ev.stopPropagation();
      if (ev.key === "Enter") { ev.preventDefault(); finish(true); }
      else if (ev.key === "Escape") { ev.preventDefault(); finish(false); }
    });
    inp.addEventListener("blur", () => finish(true));
  };
  const deleteRuler = (k: number) => {
    const j = rulers.findIndex((x) => x.n === k);
    if (j < 0) return false;
    rulers.splice(j, 1);
    if (rulerSel === k) rulerSel = null;
    if (rulerHover?.n === k) rulerHover = null;
    st.log("ruler-delete", { n: k });
    toast(`ruler ${k} deleted`);
    rulersChanged();
    return true;
  };
  /** Go to a ruler: its own view on its slice, the other two through its middle. */
  const gotoRuler = (k: number) => {
    const r = rulers.find((x) => x.n === k);
    if (!r) return;
    rulerSel = k;
    const mid = [0, 1, 2].map((a) => (r.p1[a] + r.p2[a]) / 2) as Vec3;
    jumpTo(r.p1, [r.plane]);
    jumpTo(mid, ORIENTS.filter((o) => o !== r.plane));
    if (maxView && maxView !== r.plane) setMax(r.plane);
    if (!isWhole() && offscreen(r.plane, mid)) recenter(mid);
    st.log("ruler-goto", { n: k });
    renderRulers(); drawAll();
  };
  const setRulerMode = (on: boolean) => {
    if (on && mosaic) { setMosaic(null); toast("Mosaic off: rulers are drawn in the slice views"); }
    if (on && edit && brush !== "none") setBrush("none");
    rulerMode = on;
    st.log("ruler-mode", { on });
    renderEdit(); drawAll();
  };

  // ── Esc: step out of the innermost mode ───────────────────────────────────────
  //   a stroke in progress -> ends it (kept); a ruler being drawn -> dropped; paint/erase -> stops
  //   the brush (a cluster painted from scratch with nothing painted yet is dropped); ruler mode ->
  //   off; an open cluster -> Back (closed without a decision); the mosaic -> the views; a
  //   maximized view -> restored.
  const escape = () => {
    if (painting) { endPaint(); return; }
    if (rulerDraw || rulerEdit) { rulerDraw = null; rulerEdit = null; drawAll(); return; }
    if (edit && brush !== "none") {
      if (edit.ce.m < 0 && !edit.ce.edited) back();
      else setBrush("none");
      return;
    }
    if (rulerMode) { setRulerMode(false); return; }
    if (edit) { if (editChanged()) toast("changes dropped (the finding was not decided)"); back(); return; }
    if (mosaic) { setMosaic(null); return; }
    if (max3d) { setMax3d(false); return; }
    if (maxView) setMax(null);
  };

  // a click waits until it cannot be the first half of a double-click (slice-control's window is
  // 350 ms between the two presses), so a double-click maximizes and does nothing else
  let clickTimer = 0;
  let swallowUp = false;
  const onDoubleClick = (o: Orientation) => {
    clearTimeout(clickTimer); clickTimer = 0;
    swallowUp = true;
    // paint/erase: the first click already dabbed; take it back
    const cs = clickStroke;
    clickStroke = null;
    if (cs && edit && performance.now() - cs.t < 700 && edit.ce.steps === cs.steps) { edit.ce.undo(); editStamp++; }
    setMax(maxView === o ? null : o);
  };

  // a drag in a view never outlives its button (Steve, 2026-12-27: the scroll stuck once, as if the
  // mouse-up never came). A move with no button down, the view losing its pointer capture, the
  // window losing focus, or a press anywhere else (the findings list, another view) ends it, as a
  // pointercancel does: a paint stroke or a ruler drag in progress is finished where it got to.
  const dragging = new Set<HTMLCanvasElement>();
  const endDrag = (c: HTMLCanvasElement) => {
    if (!dragging.delete(c)) return;
    c.dispatchEvent(new PointerEvent("pointercancel", { pointerId: 1, pointerType: "mouse" }));
  };
  guardDrag = (c: HTMLCanvasElement) => {
    c.addEventListener("pointerdown", (e) => { if (e.button === 0 || e.button === 1 || e.button === 2) dragging.add(c); }, { capture: true });
    c.addEventListener("pointerup", () => { dragging.delete(c); });
    c.addEventListener("pointercancel", () => { dragging.delete(c); });
    c.addEventListener("lostpointercapture", () => endDrag(c));
    // capture phase: runs before the controls' own move handler, so a stuck drag stops at once
    c.addEventListener("pointermove", (e) => { if (dragging.has(c) && e.buttons === 0 && e.pointerType === "mouse") endDrag(c); }, { capture: true });
  };
  document.addEventListener("pointerdown", (e) => { for (const c of [...dragging]) if (c !== e.target) endDrag(c); }, { capture: true });
  globalThis.addEventListener("blur", () => { for (const c of [...dragging]) endDrag(c); });
  for (const o of ORIENTS) {
    guardDrag(ov[o]);
    attachSliceControls(ov[o], {
      orient: o,
      getSlice: () => slice,
      step: (fwd) => { off[o] = sliceIx.wheel(o, off[o], fwd); snapPlane(o); },
      // left-drag: millimetres of tissue per pixel, the same in every view and every scan
      scrollMmPerPx: SCROLL_MM_PER_PX, stepMm: () => sliceIx.spacing(o),
      redraw: () => {
        const k = vsKey(o);
        if (k === lastVS[o]) { drawAll(); return; }      // a slice step, not a zoom/pan
        lastVS[o] = k;
        if (wholeSaved) wholeSaved = null;
        if (linkZoom) syncFrom(o);
        updateZoomBtn(); drawAll();
      },
      hooks: {
        onDoubleClick: () => { onDoubleClick(o); return true; },
        onLeftGrab: (u, v) => {
          if (brush !== "none" && edit) {
            edit.ce.beginStroke();
            painting = o; lastDab = null;
            document.body.classList.add("painting");
            paintAt(o, u, v); return true;
          }
          // a ruler's end (resize) or line (move), in any mode but paint/erase
          const hit = rulerHit(o, u, v);
          if (hit) {
            const r = rulers.find((x) => x.n === hit.n)!;
            const at = rasAt(o, u, v);
            rulerEdit = { o, ...hit, p1: [...r.p1] as Vec3, p2: [...r.p2] as Vec3, moved: false,
              from: hit.end === 0 ? { at, p1: [...r.p1] as Vec3, p2: [...r.p2] as Vec3 } : undefined };
            rulerSel = hit.n;
            rulerConsumed = true;
            renderRulers(); drawOverlay(o);
            return true;
          }
          if (rulerMode) {
            const p = rasAt(o, u, v), [w, h] = cssWH(o);
            rulerDraw = { o, p1: p, p2: p, x0: u * w, y0: v * h, far: 0 };
            rulerConsumed = true;
            return true;
          }
          return false;
        },
        onLeftDrag: (u, v) => {
          if (painting) { paintAt(painting, u, v); return; }
          const e = rulerEdit, d = rulerDraw;
          if (!e && !d) return;
          const p = rasAt(o, u, v);
          if (e?.end === 0 && e.from) {
            const dd = [0, 1, 2].map((i) => p[i] - e.from!.at[i]);
            e.p1 = e.from.p1.map((x, i) => x + dd[i]) as Vec3;
            e.p2 = e.from.p2.map((x, i) => x + dd[i]) as Vec3;
            e.moved = true;
          } else if (e) {
            e[e.end === 1 ? "p1" : "p2"] = p;
            e.moved = true;
          } else if (d) {
            const [w, h] = cssWH(o);
            d.p2 = p;
            d.far = Math.max(d.far, Math.hypot(u * w - d.x0, v * h - d.y0));
          }
          drawOverlay(o);
        },
        onLeftDrop: (movedPx) => {
          if (painting) {
            endPaint();
            clickStroke = movedPx < 4 && edit ? { t: performance.now(), steps: edit.ce.steps } : null;
            return;
          }
          const e = rulerEdit;
          if (e) {
            rulerEdit = null;
            const r = rulers.find((x) => x.n === e.n);
            if (r && e.moved) {
              r.p1 = r2(e.p1); r.p2 = r2(e.p2);
              st.log("ruler-edit", { n: r.n, p1: r.p1, p2: r.p2, mm: +rulerLen(r.p1, r.p2).toFixed(1), moved: e.end === 0 });
              rulersChanged();
            } else drawAll();
            return;
          }
          const d = rulerDraw;
          rulerDraw = null;
          if (!d) return;
          const len = rulerLen(d.p1, d.p2);
          if (d.far >= NEW_MIN_PX && len >= NEW_MIN_MM) {
            const r: Ruler = { n: ++rulerSeq, name: "", p1: r2(d.p1), p2: r2(d.p2), plane: d.o, created_at: new Date().toISOString(), created_by: cfg.user };
            rulers.push(r);
            rulerSel = r.n;
            st.log("ruler", { n: r.n, plane: r.plane, p1: r.p1, p2: r.p2, mm: +len.toFixed(1) });
            rulersChanged();
          } else { toast("drag across the node to measure it"); drawAll(); }
        },
        onHover: (u, v) => {
          const hit = brush === "none" ? rulerHit(o, u, v) : null;
          const prev = rulerHover;
          rulerHover = hit ? { o, ...hit } : null;
          if (prev?.n !== rulerHover?.n || prev?.end !== rulerHover?.end || prev?.o !== rulerHover?.o) {
            drawOverlay(o);
            if (prev && prev.o !== o) drawOverlay(prev.o);
          }
          ov[o].style.cursor = hit ? (hit.end === 0 ? "move" : "grab") : "";
        },
      },
    });
    ov[o].addEventListener("pointerenter", () => setActive(o));
    ov[o].addEventListener("pointermove", (e) => {
      const r = ov[o].getBoundingClientRect();
      const u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
      updateProbe(o, u, v);
      // the button came up somewhere the page never heard about: the stroke is over
      if (painting && !(e.buttons & 1)) endPaint();
      // shift+move (no button): the other views jump to the point under the pointer
      if (e.shiftKey && e.buttons === 0) jumpSlices(rasAt(o, u, v), o);
      if (brush === "none" || painting) return;
      brushHover = { o, ijk: ijkAt(o, u, v) };
      drawOverlay(o);
    });
    ov[o].addEventListener("pointerleave", () => {
      $("p-" + o).style.display = "none";
      if (rulerHover?.o === o) { rulerHover = null; drawOverlay(o); }
      if (!painting && brushHover?.o === o) { brushHover = null; drawOverlay(o); }
    });
    // every press starts as nobody's (capture: before slice-control's handler marks a ruler's)
    ov[o].addEventListener("pointerdown", () => { rulerConsumed = false; }, { capture: true });
    let down: { x: number; y: number; t: number } | null = null;
    ov[o].addEventListener("pointerdown", (e) => {
      if (e.button === 0 && !e.shiftKey && !e.metaKey && !e.ctrlKey) down = { x: e.clientX, y: e.clientY, t: performance.now() };
    });
    ov[o].addEventListener("pointerup", (e) => {
      if (swallowUp) { swallowUp = false; down = null; return; }       // the second half of a double-click
      if (!down || e.button !== 0) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      const tDown = down.t, quick = performance.now() - tDown < 600;
      down = null;
      if (moved > 4 || !quick || brush !== "none" || rulerConsumed || rulerMode) return;
      const r = ov[o].getBoundingClientRect();
      const ras = slice.viewToRas(o, off[o], (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, r.width / r.height);
      clearTimeout(clickTimer);
      clickTimer = setTimeout(() => { clickTimer = 0; handleClick(o, rasToIjk(ras), ras); }, Math.max(0, 360 - (performance.now() - tDown)));
    });
  }
  globalThis.addEventListener("resize", () => { syncTiles(); drawAll(); });

  // where the annotator looked (dwell-time maps later)
  let lastView = "";
  setInterval(() => {
    const v = JSON.stringify({ off, vs: slice.getViewState() });
    if (v !== lastView) { lastView = v; st.log("view", { off: { ...off }, vs: slice.getViewState() }); }
  }, 1000);

  // ── keys ─────────────────────────────────────────────────────────────────────
  globalThis.addEventListener("keydown", (e) => {
    const el = document.activeElement as HTMLInputElement | null;
    const tag = (el?.tagName ?? "").toLowerCase();
    const typing = tag === "textarea" || (tag === "input" && el!.type !== "range" && el!.type !== "checkbox");
    // Esc always gets out: from a text box (the notes, the floor) it first leaves the box;
    // otherwise it steps out of the innermost mode (escape())
    if (e.key === "Escape") {
      e.preventDefault();
      if (typing) { el!.blur(); return; }
      if (el && el !== document.body) el.blur();
      escape();
      return;
    }
    if (typing) return;
    if ((tag === "button" || tag === "select") && (e.key === " " || e.key === "Enter")) { e.preventDefault(); (el as HTMLElement).blur(); }
    const k = e.key;
    if ((e.metaKey || e.ctrlKey) && k.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
    if ((e.metaKey || e.ctrlKey) && k.toLowerCase() === "s") { e.preventDefault(); save(false); return; }
    if (k === "ArrowUp" || k === "ArrowDown" || k === "PageUp" || k === "PageDown") {
      if (tag === "input") el!.blur();         // arrows never move a focused slider
      e.preventDefault();
      const up = k === "ArrowUp" || k === "PageUp";
      // a list on screen (a model's tab, the Decisions tab): ↑ / ↓ go through it; shift+↑ / ↓ and
      // page up / down still step slices
      if (!k.startsWith("Page") && !e.shiftKey && (typeof tab === "number" || tab === "decisions")) { listStep(up ? -1 : 1); return; }
      step(activeView, (k.startsWith("Page") ? 10 : 1) * (up ? 1 : -1));
      return;
    }
    if ((k === "ArrowLeft" || k === "ArrowRight") && !e.metaKey && !e.ctrlKey && !e.altKey) {
      if (tag === "input") el!.blur();
      e.preventDefault();
      nudgeThreshold(k === "ArrowRight" ? 1 : -1, e.repeat);
      return;
    }
    // 1-5: accept the open finding with that confidence, then the next one (Steve, 2026-12-27);
    // shift+1-5 only sets the confidence; reassigning to another class is the editor's buttons
    const conf = /^Digit([1-5])$/.exec(e.code);
    if (conf && e.shiftKey && !e.metaKey && !e.ctrlKey && !e.altKey) { e.preventDefault(); setEditConf(+conf[1]); return; }
    if (conf && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      if (!edit) { toast(`Open a finding first (↓ or n) — ${conf[1]} accepts it with confidence ${conf[1]}`); return; }
      edit.conf = +conf[1];
      accept();
      return;
    }
    if (e.metaKey || e.ctrlKey) return;
    if (k === " ") {
      e.preventDefault();
      if (tag === "input" || tag === "button") (el as HTMLElement).blur();
      toggleOverlays();
      return;
    }
    switch (k) {
      case "Enter": case "a": if (edit) accept(); else stepCluster(1); break;
      case "r": reject(); break;
      case "n": stepCluster(1); break;
      case "p": stepCluster(-1); break;
      case "]": stepTab(1); break;
      case "[": stepTab(-1); break;
      case "c": setRulerMode(!rulerMode); break;
      case "o": setOutlineMode(!outlineMode); break;
      case "x": ($("show-rej") as HTMLInputElement).click(); break;
      case "Delete": case "Backspace": {
        // the ruler under the pointer, else the one last drawn / moved / picked
        const rn = rulerHover?.n ?? rulerSel;
        if (rn == null || !deleteRuler(rn)) return;
        break;
      }
      case "b": setBrush(brush === "paint" ? "none" : "paint"); break;
      case "e": if (!edit) { toast("Open a finding first: erase takes voxels out of it"); break; } setBrush(brush === "erase" ? "none" : "erase"); break;
      case "u": undo(); break;
      case "z": toggleWhole(); break;
      case "s": save(false); break;
      case "?": globalThis.open("help/cheatsheet.html", "lnq-cheatsheet"); break;
      default: return;
    }
    e.preventDefault();
  });
  ($("b-paint") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setBrush(brush === "paint" ? "none" : "paint"); };
  ($("b-erase") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setBrush(brush === "erase" ? "none" : "erase"); };
  ($("b-disc") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setSphere(false); };
  ($("b-sphere") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setSphere(true); };
  ($("b-accept") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); accept(); };
  for (const b of document.querySelectorAll<HTMLButtonElement>("#e-conf button[data-conf]")) b.onclick = () => { b.blur(); setEditConf(+b.dataset.conf!); };
  ($("b-reject") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); reject(); };
  ($("b-reset") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); resetCluster(); };
  ($("b-back") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); escape(); };
  ($("b-ruler") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setRulerMode(!rulerMode); };
  ($("st-fill") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setOutlineMode(false); };
  ($("st-outline") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setOutlineMode(true); };
  ($("brush") as HTMLInputElement).oninput = () => {
    $("brush-v").textContent = `${($("brush") as HTMLInputElement).value} mm`;
    if (brushHover) drawOverlay(brushHover.o);
  };

  // ── save ─────────────────────────────────────────────────────────────────────
  const openedAt = new Date().toISOString();
  const activeSeconds = () => {
    let s = 0;
    for (let i = 1; i < st.events.length; i++) { const d = st.events[i].t - st.events[i - 1].t; if (d < 60_000) s += d; }
    return Math.round(s / 1000);
  };
  /** The whole case's decisions in numbers (for the worklist): by confidence, time, who, checks. */
  const caseSummary = () => {
    const byConf: Record<string, number> = { "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, none: 0 };
    for (const c of rv.decided) byConf[c.confidence == null ? "none" : String(c.confidence)]++;
    return { decisions: rv.decided.length, by_confidence: byConf, time_s: Math.round(rv.decided.reduce((t, c) => t + c.timeS, 0)),
      authors: [...new Set(rv.decided.map((c) => c.by))].sort(), agreed: rv.decided.filter((c) => c.checks.length).length,
      overridden: rv.decided.filter((c) => !!overridden(c)).length, review_of: cfg.reviewOf ?? null };
  };
  let saving = false;
  // the save's progress: on the button pressed, and as a bar under the buttons
  const saveBtnHtml = { save: $("save").innerHTML, "save-next": $("save-next").innerHTML };
  const saveProgress = (which: "save" | "save-next" | null, done = 0, total = 1, label = "") => {
    const bar = $("save-bar"), fill = bar.firstElementChild as HTMLElement;
    bar.classList.toggle("on", !!which);
    fill.style.width = which ? `${Math.round(100 * done / Math.max(1, total))}%` : "0";
    for (const id of ["save", "save-next"] as const) {
      const b = $(id) as HTMLButtonElement;
      b.disabled = !!which || !canWrite;
      b.innerHTML = which === id ? label : saveBtnHtml[id];
    }
    ($("b-next") as HTMLButtonElement).disabled = !!which;
  };
  const nextCaseUrl = () => {
    const k = cfg.cases.indexOf(caseId);
    return `lnq-annotate.html?case=${cfg.cases[(k + 1) % cfg.cases.length]}${round}`;
  };
  /** The whole save, built from the case state with no network (annotate/outbox.ts): three shared
   *  blobs, then per anatomy its label, its markups and its Annotation (bar the server's fields). */
  const buildJob = async (bits: number[]): Promise<SaveJob> => {
    const createdAt = new Date().toISOString();
    const te = new TextEncoder();
    const rulersOut = rulers.map((r) => ({ n: r.n, name: r.name, p1: r.p1, p2: r.p2, length_mm: +rulerLen(r.p1, r.p2).toFixed(2),
      plane: r.plane, slice_ijk: rasToIjk(r.p1)[NORMAL_AXIS[r.plane]], created_at: r.created_at, created_by: r.created_by }));
    const notes = ($("notes") as HTMLTextAreaElement).value;
    const blobs: JobBlob[] = [
      { key: "events", name: `${caseId}_events.jsonl`, mime: "application/x-ndjson", bytes: te.encode(st.events.map((e) => JSON.stringify(e)).join("\n") + "\n") },
      // the whole case's decisions (every cluster's voxels as runs): one blob, in every anatomy saved
      { key: "review", name: `${caseId}_review.json`, mime: "application/json", bytes: te.encode(JSON.stringify(rv.serialize())) },
    ];
    // the labels as runs (one pass over the volume); their .seg.nrrd bytes are made when sent
    const masks = st.maskRuns(), rej = masks[4].count ? masks[4] : null;
    if (rej) blobs.push({ key: "rejected", name: `${caseId}_rejected.seg.nrrd`, mime: "application/octet-stream",
      nrrd: { header: rejectedHeader(st), n: st.n, runs: Int32Array.from(rej.runs) } });
    const anatomies: JobAnatomy[] = [];
    for (const bit of bits) {
      const md = models[st.slotOf(bit)], slot = st.slotOf(bit);
      const proj = cfg.projects[md.anatomy];
      if (!proj) continue;
      const mine = rv.decided.filter((c) => c.anatomy === bit || c.model === slot);
      const mr = masks[bit];
      const seg = { voxels: mr.count, ml: mr.count * st.voxelMl, extent: mr.count ? [mr.lo, mr.hi] : null };
      blobs.push({ key: `seg:${md.anatomy}`, name: `${caseId}_${md.anatomy}.seg.nrrd`, mime: "application/octet-stream",
        nrrd: { header: segHeader(st, bit, mr.count, mr.lo, mr.hi), n: st.n, runs: Int32Array.from(mr.runs) } },
        { key: `mk:${md.anatomy}`, name: `${caseId}_${md.anatomy}.mrk.json`, mime: "application/json", bytes: te.encode(markupsJson(st, bit, mine)) });
      const pg = rv.progress(bit);
      const done = complete[bit] && pg.unset === 0;
      anatomies.push({ anatomy: md.anatomy, projectId: proj.project_id, seg: `seg:${md.anatomy}`, mk: `mk:${md.anatomy}`, doc: {
        created_by: cfg.user, project_id: proj.project_id, case_id: caseId, study_uid: null,
        status: done ? "approved" : "in_progress",
        producer: { kind: "manual", label: `lnq-annotate-web ${APP_VERSION}`, model_generation_id: null },
        notes, anatomy: md.anatomy, model: md.model, complete: done,
        voxels: seg.voxels, ml: +seg.ml.toFixed(3), extent_ijk: seg.extent,
        review: {
          schema: 2, threshold: { code: rv.thr[slot], p_lo: pLo(rv.thr[slot]) }, floor_ml: rv.floorMl, split_h: SPLIT_H,
          accepted: mine.filter((c) => c.status === "accepted" && c.anatomy === bit).length,
          rejected: mine.filter((c) => c.status === "rejected").length,
          reassigned_out: mine.filter((c) => c.status === "accepted" && c.anatomy !== bit).length,
          reassigned_in: mine.filter((c) => c.status === "accepted" && c.anatomy === bit && c.model >= 0 && c.model !== slot).length,
          unset: pg.unset, hidden_small: rv.unset(slot).hidden,
          anatomy: anat ? { tool: anat.doc.tool, version: anat.doc.version, created_at: anat.doc.created_at, rules: anat.doc.regions.rules } : null,
          case: caseSummary(),
        },
        rulers: rulersOut,
        quant: meta.quant.id, timing: { opened_at: openedAt, saved_at: createdAt, active_s: activeSeconds() },
        app_version: APP_VERSION, payload: { version: "v1", worker_version: meta.worker_version, seg0_sha256: meta.seg0.sha256 },
        dev: cfg.dev,
      } });
    }
    return { id: `${cfg.db}|${caseId}|${createdAt}|${crypto.randomUUID().slice(0, 8)}`, db: cfg.db, caseId, user: cfg.user, createdAt,
      state: "pending", tries: 0, blobs, events: "events", review: "review", rejected: rej ? "rejected" : null,
      rejectedVoxels: rej?.count ?? null, anatomies, notes, rulers: rulersOut,
      complete: Object.fromEntries(models.map((md) => [md.anatomy, complete[md.bit]])) };
  };
  /** What a save changed is written (or, without browser storage, uploaded): the page is clean again. */
  const markSaved = () => { st.dirty.clear(); rulersDirty = false; unsaved = false; };
  const save = async (next: boolean) => {
    if (saving) return;
    if (!canWrite) { toast(`view only: ${me.user} cannot save in ${cfg.db}`); return; }
    if (edit && editChanged()) { toast("Accept, reject or go Back (esc) on the open finding first"); return; }
    if (edit) back();
    const bits = [...st.dirty].sort();
    // only the rulers or the notes changed: they still need a save, so one anatomy carries them
    if (!bits.length && (rulersDirty || unsaved)) bits.push(typeof tab === "number" ? tab : modelTabs[0]);
    const which = next ? "save-next" : "save";
    if (!bits.length) {
      // nothing to save: nothing is written (Save & next just goes on)
      toast("nothing changed since the last save");
      if (next) { saveProgress(which, 1, 1, nextCase ? `Opening ${nextCase}…` : "Opening…"); location.href = nextCaseUrl(); }
      return;
    }
    saving = true;
    let job: SaveJob | null = null, kept = false;
    try {
      // the lists must be complete (the unset counts are saved): wait for the basins if need be
      if (!rv.ready()) { saveProgress(which, 0, 1, "Listing findings…"); await rv.whenReady(); }
      st.log("save", { bits, next });
      saveProgress(which, 0, 1, "Preparing…");
      $("save-state").textContent = "saving…";
      job = await buildJob(bits);
      // into this browser first: from here the save survives a failed upload, a closed tab, the next page
      kept = await outboxP && await putJob(job).then(() => true, (e) => { console.warn("outbox:", e); return false; });
      if (kept) markSaved();
      if (next && kept) {
        // Save & next: the next case's page sends it while it opens (and shows how it went)
        saveProgress(which, 1, 1, nextCase ? `Opening ${nextCase}…` : "Opening…");
        location.href = nextCaseUrl();
        return;
      }
      let saved: string[] = [];
      if (kept) {
        const failed = await drain(cfg, (e) => {
          if (e.job.id !== job!.id) bgEvent(e);
          else if (e.phase === "step") saveProgress(which, e.done!, e.total!, `Saving… ${e.done}/${e.total}`);
          else if (e.phase === "done") saved = e.saved ?? [];
        }, caseId);
        const mine = failed.find((f) => f.id === job!.id);
        if (mine) throw new Error(mine.error ?? "upload failed");
      } else {
        saved = await uploadJob(cfg, job, (d, t) => saveProgress(which, d, t, `Saving… ${d}/${t}`));
        markSaved();
      }
      hideSaveAlert(job.id);
      $("save-state").textContent = `saved ${saved.join(", ")} · ${new Date().toLocaleTimeString()}`;
      ($("save-state") as HTMLElement).style.color = "#7ad992";
      toast(`saved to ${cfg.db}: ${saved.join(", ")}`);
      if (next) {
        saveProgress(which, 1, 1, nextCase ? `Opening ${nextCase}…` : "Opening…");
        location.href = nextCaseUrl();
        return;
      }
      saveProgress(null);
    } catch (err) {
      saveProgress(null);
      const msg = (err as Error).message ?? String(err);
      $("save-state").textContent = kept ? "NOT SENT — kept in this browser" : "SAVE FAILED";
      ($("save-state") as HTMLElement).style.color = "#ff6b74";
      status(`save failed: ${msg}`, true);
      showSaveAlert(job && kept ? job : null, caseId, msg);
    } finally {
      saving = false;
    }
  };
  // ── saves still in this browser: sent in the background (the previous case's Save & next, or one
  // that failed); a failure stays on screen until it goes through
  const bgLine = $("bg-save");
  const bgEvent = (e: DrainEvent) => {
    const who = e.job.caseId === caseId ? "this case" : e.job.caseId;
    if (e.phase === "start") { bgLine.textContent = `${who}: sending the save…`; bgLine.style.color = ""; }
    else if (e.phase === "step") bgLine.textContent = `${who}: sending the save… ${Math.round(100 * e.done! / Math.max(1, e.total!))}% (${e.done}/${e.total})`;
    else if (e.phase === "done") {
      bgLine.textContent = `${who}: saved ✓ ${e.saved!.join(", ")}`; bgLine.style.color = "#7ad992";
      hideSaveAlert(e.job.id);
    } else if (e.phase === "failed") { bgLine.textContent = `${who}: save NOT sent`; bgLine.style.color = "#ff6b74"; showSaveAlert(e.job, e.job.caseId, e.error ?? "failed"); }
  };
  let bgBusy = false;
  const sendKept = async () => {
    if (bgBusy || !(await outboxP)) return;
    bgBusy = true;
    try { await drain(cfg, bgEvent); } catch (err) { console.warn("outbox:", err); } finally { bgBusy = false; }
  };
  /** The save-failed alert: on top of the page until the save goes through (Retry sends it again). */
  const shownAlerts = new Set<string>();
  const showSaveAlert = (j: SaveJob | null, cid: string, msg: string) => {
    const el = $("save-alert");
    if (j) shownAlerts.add(j.id);
    el.innerHTML = `<b>Save of ${escHtml(cid)} failed</b>: ${escHtml(msg)}. ` +
      (j ? "It is kept in this browser and will be sent again (also each time a case opens)." : "Nothing was kept: save again before leaving this case.") +
      ` <button id="save-retry">${j ? "Retry now" : "Save again"}</button> <button id="save-alert-x" title="hide (the save is still kept)">×</button>`;
    el.hidden = false;
    ($("save-retry") as HTMLButtonElement).onclick = () => { el.hidden = true; if (j) sendKept(); else save(false); };
    ($("save-alert-x") as HTMLButtonElement).onclick = () => { el.hidden = true; };
  };
  const hideSaveAlert = (id: string) => { if (shownAlerts.delete(id) && !shownAlerts.size) $("save-alert").hidden = true; };
  ($("save") as HTMLButtonElement).onclick = () => save(false);
  ($("save-next") as HTMLButtonElement).onclick = () => save(true);
  ($("undo") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); undo(); };
  ($("notes") as HTMLTextAreaElement).oninput = () => markUnsaved();
  globalThis.addEventListener("beforeunload", (e) => { if (unsaved) e.preventDefault(); });

  // ── display controls ─────────────────────────────────────────────────────────
  ($("show-rej") as HTMLInputElement).onchange = (e) => {
    labels.showRejected = (e.target as HTMLInputElement).checked; labels.writePalette();
    st.log("layer", { rejected: labels.showRejected }); (e.target as HTMLElement).blur(); drawAll();
  };
  ($("show-anat") as HTMLInputElement).onchange = (e) => setShowAnat((e.target as HTMLInputElement).checked);
  ($("anat-alpha") as HTMLInputElement).value = String(anatAlpha);
  ($("anat-alpha") as HTMLInputElement).oninput = (e) => {
    anatAlpha = +(e.target as HTMLInputElement).value;
    try { localStorage.setItem("lnqa.anatAlpha", String(anatAlpha)); } catch { /* storage blocked */ }
    drawAll();
  };
  ($("show-others") as HTMLInputElement).onchange = (e) => {
    showOthers = (e.target as HTMLInputElement).checked;
    st.log("layer", { others: showOthers }); (e.target as HTMLElement).blur();
    for (let b = 0; b < 4; b++) labels.visible[b] = tab === "finish" || (typeof tab === "number" && (b === tab || showOthers));
    labels.writePalette(); drawAll();
  };
  ($("fill") as HTMLInputElement).oninput = (e) => {
    fillOpacity = +(e.target as HTMLInputElement).value / 100;
    if (outlineMode) setOutlineMode(false);           // moving the fill slider means: show the fill
    else { applyOverlayStyle(); drawAll(); }
  };
  ($("link-zoom") as HTMLInputElement).onchange = (e) => { linkZoom = (e.target as HTMLInputElement).checked; (e.target as HTMLInputElement).blur(); };
  ($("zoom-toggle") as HTMLButtonElement).onclick = () => toggleWhole();
  const wlSel = $("wl-preset") as HTMLSelectElement;
  for (const name of Object.keys(CT_PRESETS)) {
    const o = document.createElement("option"); o.value = name; o.textContent = name;
    if (name === "CT-Abdomen") o.selected = true;
    wlSel.appendChild(o);
  }
  wlSel.onchange = () => {
    let [w, l] = CT_PRESETS[wlSel.value];
    if (w === 0) { const [lo, hi] = prep.ct.range; w = hi - lo; l = (hi + lo) / 2; }
    slice.setWindowLevel(w, l); ms.setWindowLevel(w, l); wlSel.blur(); drawAll();
  };

  mark("ui-setup");
  // ── go: the CT tab, the whole scan, no overlays ──────────────────────────────
  applyOverlayStyle(); renderRulers();
  jumpTo(focus);
  rememberVS(); updateZoomBtn();
  applyTabDisplay();
  uiReady = true;
  // the lists: ~10 rows at least, ~20 at most (CSS). On a short window the panel would scroll: the
  // list gives back what it overflows by, down to 10 rows, so Save stays in view
  const asideEl = document.querySelector("aside") as HTMLElement;
  let fitQueued = false;
  const fitList = () => {
    if (fitQueued) return;
    fitQueued = true;
    requestAnimationFrame(() => {
      fitQueued = false;
      const row = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--row")) || 22;
      for (const id of ["clist", "dlist"]) {
        const el = document.getElementById(id) as HTMLElement | null;
        if (!el || !el.offsetParent) continue;
        el.style.maxHeight = "";
        const over = asideEl.scrollHeight - asideEl.clientHeight;
        if (over > 0) el.style.maxHeight = `${Math.max(10 * row, el.clientHeight - over)}px`;
      }
    });
  };
  const fitObs = new ResizeObserver(fitList);
  fitObs.observe(asideEl);
  for (const c of asideEl.querySelectorAll(":scope > *, #c-body, #d-body")) fitObs.observe(c);
  fitList();
  if (fromCopy) {
    $("save-state").textContent = "opened from this browser's copy: not on the server yet";
    ($("save-state") as HTMLElement).style.color = "#ff6b74";
    $("save-state").title = savedError ?? "";
  }
  // saves kept in this browser (the previous case's Save & next): sent now, in the background
  setTimeout(() => { sendKept(); }, 0);
  // the anatomy, when this case has it (never holds the page up)
  renderAnatState();
  setTimeout(async () => {
    anat = await loadAnatomy(authFetch, `${cfg.payloadBase}/${caseId}`, st.dims, (name) => { const s2 = models.findIndex((m) => m.anatomy === name); return s2 >= 0 ? models[s2].bit : -1; },
      (m) => console.info(m));
    anatState = anat ? "ok" : "none";
    anatStamp++;
    st.log("anatomy", anat ? { tool: anat.doc.tool, version: anat.doc.version } : { none: true });
    renderAnatState(); renderPanel(); drawAll();
  }, 0);
  const loadedMsg = `${st.dims.join("×")} · loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s` +
    (fromCopy ? " · opened from this browser's copy (not on the server yet)" : latest ? " · resumed" : "") + (oldSaves && !latest ? " · an earlier tool's saves are not loaded" : "");
  // prepare the NEXT case in the background so "Save & next" opens it from disk (one worker, low
  // priority, streamed to the cache; only this case and the next one are kept)
  const kk = cfg.cases.indexOf(caseId);
  const nextCase = kk >= 0 && cfg.cases.length > 1 ? cfg.cases[(kk + 1) % cfg.cases.length] : null;
  const prefetch: PrefetchState = { caseId: nextCase ?? "", done: !nextCase };
  const readyMsg = () => (ctDoneMsg || loadedMsg) + (prefetch.done && nextCase && !prefetch.skipped && !prefetch.error ? " · next case ready" : "");
  /** Under Save & next: how far the next case's preparation is (ready: it opens from the disk). */
  const showNext = () => {
    const el = $("next-state");
    if (!nextCase) { el.textContent = ""; return; }
    const MB = (b: number) => Math.round(b / 1e6);
    if (q.has("noprefetch")) el.textContent = `next case ${nextCase}: not prepared ahead (?noprefetch)`;
    else if (prefetch.done) {
      el.textContent = prefetch.error ? `next case ${nextCase}: not prepared (${prefetch.error}) — it downloads when opened`
        : prefetch.skipped ? `next case ${nextCase}: not prepared (${prefetch.skipped})` : `next case ${nextCase}: ready ✓ (opens at once)`;
      el.style.color = prefetch.error || prefetch.skipped ? "#ff8a5c" : "#7ad992";
    } else if (prefetch.total != null) {
      const b = prefetch.bytes ?? 0, t = Math.max(1, prefetch.total);
      el.textContent = `next case ${nextCase}: preparing ${Math.round(100 * b / t)}% (${MB(b)} / ${MB(t)} MB)`;
    } else el.textContent = prog && prog.count < prog.loaded.length ? `next case ${nextCase}: prepared once this CT is in` : `next case ${nextCase}: preparing…`;
  };
  prefetch.onChange = showNext;
  showNext();
  (globalThis as unknown as { __lnqaPrefetch: PrefetchState }).__lnqaPrefetch = prefetch;
  pruneCache(nextCase ? [caseId, nextCase] : [caseId]);
  if (nextCase && !q.has("noprefetch")) {
    // not while this case's CT is still arriving: it would share the bandwidth
    (prog ? prog.done : Promise.resolve()).catch(() => {}).then(() => setTimeout(() => {
      prefetchCase(nextCase, cfg.payloadBase,
        async () => (await authFetch(`${cfg.payloadBase}/${nextCase}/meta.json`, { cache: "no-store" })).json(), prefetch)
        .then(() => {
          if (prefetch.error || prefetch.skipped) console.warn(`next case ${nextCase} not prepared: ${prefetch.error ?? prefetch.skipped}`);
          else console.info(`next case ${nextCase} prepared in ${prefetch.ms} ms (${prefetch.fromCache}/5 already cached)`);
          if ($("status").textContent === (ctDoneMsg || loadedMsg)) status(readyMsg());
        });
    }, 1500));
  }
  if (!prog || prog.count < prog.loaded.length) status(prog ? `CT arriving: ${prog.count} / ${prog.loaded.length} slabs — you can start reading` : loadedMsg);
  mark("first-frame");
  console.info("LNQ Annotate load timing (ms)", loadTiming);
  st.log("load-timing", loadTiming);

  // test seam (web/test/annotate-review.ts, annotate-tools.ts, help/capture-shots.ts)
  (globalThis as unknown as { __lnqa: unknown }).__lnqa = {
    st, rv, cfg, caseId, save, undo, toggleWhole, me, canWrite, authStats, getDoc, ready: true, loadTiming,
    /** A CT arriving slab by slab: how far it is (null: it was not). */
    ctProgress: () => prog && { count: prog.count, total: prog.loaded.length, loaded: Array.from(prog.loaded), slab: prog.slabs.slab },
    ctDone: () => prog ? prog.done.then(() => true, (e: Error) => e.message) : Promise.resolve(true),
    /** A checksum of the whole CT as the views have it (half floats), to compare with the NRRD's. */
    ctSum: () => { let h = 0; for (let i = 0; i < ctHalf.length; i++) h = (Math.imul(h, 31) + ctHalf[i]) | 0; return h; },
    unsaved: () => unsaved,
    tab: () => tab, setTab, stepTab, complete: () => [...complete], setComplete,
    clickIjk: (ijk: Vec3i) => handleClick(null, ijk, ijkToRas(ijk)),
    rows: () => typeof tab === "number" ? rowsOf(tab).map((c) => ({ key: c.key, id: c.id, status: c.status, anatomy: c.anatomy, model: c.model,
      voxels: c.voxels.length, ml: rv.ml(c), peakIjk: st.ijkOf(c.peakIdx), peakP: pLo(c.peak), lo: c.lo, hi: c.hi })) : [],
    openKey: (key: string) => { const c = typeof tab === "number" ? rowsOf(tab).find((x) => x.key === key) : null; if (c) openCluster(c); return !!c; },
    setThreshold: (p: number) => { thrSlider.value = String(codeToSlider(codeOf(p), TICKS, SLIDER_LO_P)); thrSlider.dispatchEvent(new Event("input")); thrSlider.dispatchEvent(new Event("change")); },
    threshold: () => typeof tab === "number" ? pLo(rv.thr[st.slotOf(tab)]) : null,
    setExtent: (p: number) => { extSlider.value = String(codeToSlider(codeOf(p), TICKS, SLIDER_LO_P)); applyExtent(); },
    edit: () => edit && { key: edit.c.key, id: edit.c.id, status: edit.c.status, bit: edit.bit, code: edit.ce.code, locked: edit.ce.locked,
      edited: edit.ce.edited, steps: edit.ce.steps, voxels: extentVoxels(), lifted: !!edit.lifted, conf: edit.conf, by: edit.c.by },
    /** The Decisions tab's rows (the filter applied), and its filter. */
    dRows: () => dRows().map((c) => ({ key: c.key, id: c.id, status: c.status, anatomy: c.anatomy, by: c.by, confidence: c.confidence,
      timeS: c.timeS, openS: c.openS, checks: c.checks.map((k) => k.by), history: c.history.map((h) => [h.status, h.by]), checked: checkedByMe(c) })),
    dFilter: () => ({ cut: dCut, unrated: dUnrated }),
    openDecision: (key: string) => { const c = rv.decided.find((x) => x.key === key); if (c) openCluster(c); return !!c; },
    accept, reject, back, resetCluster, quickDecide: (key: string, s: "accepted" | "rejected") => {
      const c = typeof tab === "number" ? rowsOf(tab).find((x) => x.key === key) : null; if (c) quickDecide(c, s); return !!c;
    },
    stepCluster, overlaysHidden: () => overlaysHidden, toggleOverlays,
    candLoops: (o: Orientation = "axial") => loopsOf(o, candCache, candStamp, candBox, CAND)?.loops.length ?? 0,
    /** Another class's decided clusters touching the open finding (ids), its dashed loops on view o, and a take-over. */
    near: () => nearNow().map((c) => ({ id: c.id, status: c.status, anatomy: c.anatomy, model: c.model, voxels: c.voxels.length })),
    anatomy: () => ({ state: anatState, tool: anat?.doc.tool ?? null, version: anat?.doc.version ?? null }),
    anatFlags: (key: string) => { const c = typeof tab === "number" ? rowsOf(tab).find((x) => x.key === key) : rv.decided.find((x) => x.key === key);
      return c ? anatFlagsOf(c).map((f) => ({ kind: f.kind, level: f.level, short: f.short, code: f.code, frac: f.frac, suggest: f.suggest ?? null })) : null; },
    anatLoops: (o: Orientation = "axial") => { drawAll(); return anatOutlineCache[o]?.loops.loops.length ?? 0; },
    setShowAnat, showAnat: () => showAnat,
    /** The probe's text at a voxel (as if the mouse were over it). */
    probeAt: (ijk: Vec3i) => (probeHtml(ijk) ?? "").replace(/<[^>]+>/g, ""),
    /** Opaque pixels of the anatomy image last drawn in view o (0: none drawn). */
    anatPixels: (o: Orientation = "axial") => { drawAll(); const c = anatImg[o]?.canvas; if (!c || !showAnat) return 0;
      const d = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data; let n = 0; for (let q = 3; q < d.length; q += 4) if (d[q]) n++; return n; },
    nearLoops: (o: Orientation = "axial") => { drawAll(); return (nearCache[o]?.parts ?? []).reduce((n, p) => n + p.loops.loops.length, 0); },
    takeOver: (id: number) => { const c = nearNow().find((x) => x.id === id); if (c) takeOver(c); return !!c; },
    rivals: (key: string) => { const c = typeof tab === "number" ? rowsOf(tab).find((x) => x.key === key) : null;
      return c ? rv.rivals(c).map((r) => ({ anatomy: models[r.slot].anatomy, p: pLo(r.code), own: pLo(r.own) })) : null; },
    antsLoops: (o: Orientation = "axial") => antsOf(o)?.loops.length ?? 0,
    probeText: (o: Orientation = "axial") => $("p-" + o).textContent, step: (k: number) => step("axial", k), sliceIndex: () => sliceIndex("axial"),
    /** Page (CSS px) position of a voxel in a view: the user-guide screenshots point arrows at it. */
    screenOf: (o: Orientation, ijk: Vec3i) => {
      const r = ov[o].getBoundingClientRect();
      const qq = slice.rasToView(o, off[o], ijkToRas(ijk), r.width / r.height);
      return [r.left + qq.u * r.width, r.top + qq.v * r.height];
    },
    sliceTo: (ijk: Vec3i) => { jumpTo(ijkToRas(ijk)); drawAll(); },
    setBrush: (b: "none" | "paint" | "erase") => setBrush(b), brush: () => brush, painting: () => painting, setSphere, sphere: () => sphere,
    rulers: () => rulers.map((r) => ({ ...r, mm: +rulerLen(r.p1, r.p2).toFixed(2) })), rulerMode: () => rulerMode, setRulerMode,
    rulerSel: () => rulerSel, rulersDirty: () => rulersDirty, gotoRuler, deleteRuler,
    maxView: () => maxView, max3d: () => max3d, setMax, setMax3d, outlineMode: () => outlineMode, setOutlineMode,
    /** The mosaic: its orientation, its tiles in order (key, rank), its slice and field of view. */
    mosaic: () => mosaic && { orient: mosaic, keys: [...tileOrder], ranks: tileOrder.map((k) => tiles.get(k)!.rank), k: mosK,
      fovMm: ms.spanMmFor(mosaic) / ms.getViewState()[mosaic].zoom, pan: ms.getViewState()[mosaic],
      cur: [...tiles.values()].filter((t) => t.el.classList.contains("cur")).map((t) => t.key) },
    setMosaic, thrHeld: () => thrHeld,
    /** Page (CSS px) position of a tile's centre (for a CDP click). */
    tileAt: (key: string) => { const t = tiles.get(key); if (!t) return null; const r = t.o.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2, r.width]; },
    /** Each visible tile's own outline, as loop counts (0: the finding is not on its slice). */
    tileLoops: () => [...tiles.values()].map((t) => withTile(t.c, (k) => clusterLoops(t.c, NORMAL_AXIS[mosaic!], k, [0, 0, 0], st.dims.map((d) => d - 1)).loops.length)),
    scrollMmPerPx: SCROLL_MM_PER_PX,
    jumpMark: () => jumpMark && { ijk: rasToIjk(jumpMark.ras), live: performance.now() < jumpMark.until },
    /** The 3D view's pick at (u, v) in [0, 1] (RAS, or null for no surface there). */
    pick3d: async (u: number, v: number) => await view3d.pick(u, v),
    view3d,
    offsets: () => ({ ...off }), sliceIndexOf: (o: Orientation) => sliceIndex(o),
    /** The saves kept in this browser (annotate/outbox.ts), without their bytes. */
    outboxJobs: async () => (await allJobs()).map((j) => ({ id: j.id, caseId: j.caseId, db: j.db, state: j.state, error: j.error ?? null,
      createdAt: j.createdAt, written: j.anatomies.map((a) => ({ anatomy: a.anatomy, projectId: a.projectId, written: a.written ?? null })) })),
    basinsReady: () => rv.ready(),
    /** Page (CSS px) position of an RAS point in a view. */
    screenOfRas: (o: Orientation, ras: Vec3) => {
      const r = ov[o].getBoundingClientRect();
      const qq = slice.rasToView(o, off[o], ras, r.width / r.height);
      return [r.left + qq.u * r.width, r.top + qq.v * r.height];
    },
  };
}

main().catch((e) => { console.error(e); status(String(e), true); });
