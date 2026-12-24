/**
 * LNQ Annotate: review the four LNQ segmentations slice by slice and correct them.
 *
 * Workflow (Steve, 2026-11-22):
 *   - A case opens on the four per-anatomy segmentations only (no probability display).
 *   - ↑/↓ step the axials slice by slice (PgUp/PgDn ×10) for careful review.
 *   - Click a segmented node  -> edit it: the extent slider re-thresholds it (limited only by the
 *     scan edge), paint / erase refine it, Remove node / Keep: true positive decide it.
 *   - Click an unlabelled spot -> the other views jump there and the node grows from the model with
 *     the strongest residual; the extent slider sets its threshold until it matches the node; paint
 *     / erase refine it; ⏎ returns to review. No residual there -> paint it and pick the anatomy.
 *   - Remove mode (r): a click removes a node as a false positive; a fused node is split along the
 *     probability valley and only the clicked part goes.
 *   - Large outputs: nodes at least the flag size (slider) are listed as possible false positives
 *     until the annotator keeps (true positive) or removes each one (2026-11-23: MED_LYMPH_087's
 *     4 L abdominopelvic conglomerate is real).
 *   - Candidates: node-sized connected components of the model probability at a selectable
 *     threshold whose Dice with the existing segmentation is <= 0.5 (missed or under-segmented
 *     nodes). Click one -> jump + the same extent editor at that threshold.
 *
 * Rendering uses SlicerLive's SliceRenderer (label overlay r8uint + palette; residual as an
 * optional foreground layer). URL: lnq-annotate.html?case=MED_LYMPH_087
 */
import { initDevice } from "@slicerlive/render/device.ts";
import { SliceRenderer, type Orientation } from "@slicerlive/render/slice-renderer.ts";
import { SliceInteractor } from "@slicerlive/render/slice-interactor.ts";
import { attachSliceControls } from "@slicerlive/render/demos/slice-control.ts";
import { drawCross } from "@slicerlive/render/demos/crosshair.ts";
import { SceneRenderer } from "@slicerlive/render/scene-renderer.ts";
import { ImageField } from "@slicerlive/render/fields.ts";
import { attachCameraControls, framedCamera } from "@slicerlive/render/demos/camera-control.ts";
import { patientToTextureFromIjkToRAS, volumeAABBFromIjkToRAS, type Vec3 } from "@slicerlive/render/mat4.ts";
import { CT_PRESETS } from "./lnq-review-scene.ts";
import { fetchTypedNrrd } from "./annotate/nrrd-typed.ts";
import { ANAT_MASK, type Candidate2, CaseState, type LargeComp, type Meta, NEW, PREVIEW, REJ, SEL, type Vec3i } from "./annotate/case-state.ts";
import { createCtTextureFromHalf, LabelTexture, ResidualTexture, takeChangedBox } from "./annotate/gpu-volumes.ts";
import { halfToFloat } from "./annotate/half.ts";
import { openCase, type PrefetchState, prefetchCase, pruneCache } from "./annotate/prep-client.ts";
import { codeOf, codeToSlider, fmtP, pLo, sliderToCode } from "./annotate/quant.ts";
import { markupsJson, rejectedNrrd, segNrrd, sha256Hex } from "./annotate/writers.ts";
import { type AnnotateConfig, getDoc, headAnnotation, putAnnotation, putBlob } from "./annotate/chronicle.ts";
import { authFetch, authStats, whoAmI } from "./annotate/auth.ts";
import { maskLoops } from "./annotate/contour.ts";

const APP_VERSION = "0.2.0-prototype";
const ORIENTS: Orientation[] = ["axial", "coronal", "sagittal"];
const NORMAL_AXIS: Record<Orientation, 0 | 1 | 2> = { sagittal: 0, coronal: 1, axial: 2 };
const TICKS = 1000;
const SLIDER_LO_P = 1e-6;
const $ = (id: string) => document.getElementById(id)!;
const status = (m: string, err = false) => { const e = $("status"); e.textContent = m; e.style.color = err ? "#ff6b74" : "#9fb3d0"; };
let toastTimer = 0;
const toast = (m: string) => {
  const t = $("toast"); t.textContent = m; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 2800);
};
const hex = (c: number[]) => "#" + c.map((v) => Math.round(v).toString(16).padStart(2, "0")).join("");
const brighter = (c: number[]) => c.map((v) => v + (255 - v) * 0.55);

/** Residual heat LUT (optional layer): black -> teal -> cyan -> white, a hue no anatomy uses. */
function iceLUT(): Uint8Array {
  const stops: [number, number, number][] = [[0, 30, 45], [0, 85, 130], [0, 170, 230], [110, 225, 255], [255, 255, 255]];
  const lut = new Uint8Array(256 * 4);
  for (let i = 1; i < 256; i++) {
    const x = (i / 255) * (stops.length - 1), k = Math.min(Math.floor(x), stops.length - 2), f = x - k;
    for (let c = 0; c < 3; c++) lut[i * 4 + c] = stops[k][c] + (stops[k + 1][c] - stops[k][c]) * f;
    lut[i * 4 + 3] = 255;
  }
  return lut;
}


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

/** One node being edited. */
interface Edit {
  kind: "new" | "paint" | "existing";
  bit: number;          // anatomy the node belongs to
  m: number;            // model slot whose probability sets the extent (-1: paint only)
  seed: Vec3i;
  ras: Vec3;
  peak: number;         // model code at the seed (the extent can't exceed it)
  code: number;         // current extent threshold
  locked: boolean;      // after paint/erase the threshold no longer applies
  source: "click" | "candidate" | "existing";
  undoDepth: number;    // Cancel reverts to here
  changed: boolean;
}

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
  const cfg = await (await authFetch("config.json", { cache: "no-store" })).json() as AnnotateConfig;
  // who saves is the signed-in user (production: lnq-auth; dev server: its fixed dev user)
  const me = await whoAmI();
  cfg.user = me.user;
  const canWrite = me.canWrite;
  const caseId = q.get("case") ?? cfg.cases[0];
  const base = `${cfg.payloadBase}/${caseId}`;
  if (cfg.dev) { $("dev").style.display = "inline"; $("dev").textContent = `DEV · ${cfg.db}`; }
  showWho(me, canWrite);
  $("case-label").textContent = caseId;
  document.title = `LNQ Annotate · ${caseId}`;
  if (!("gpu" in navigator)) { status("WebGPU not available — needs Chrome/Edge 113+ or Safari 18+.", true); return; }

  // ── load ─────────────────────────────────────────────────────────────────────
  const t0 = performance.now();
  mark("config+auth");
  status("loading case…");
  const meta = await (await authFetch(`${base}/meta.json`, { cache: "no-store" })).json() as Meta;
  // The CT and the four models' probability codes, converted to what the viewer uses: read from
  // the browser's cache when already prepared (the previous case prepares this one in the
  // background), else downloaded and converted in parallel workers (annotate/prep-client.ts).
  const preparing = openCase(caseId, cfg.payloadBase, meta, (m) => status(m));
  preparing.catch(() => {});                       // awaited below
  const seg0 = await fetchTypedNrrd(`${base}/${meta.seg0.file}`);
  mark("seg0");
  const prep = await preparing;
  mark(prep.fromCache === 5 ? "prepared (cached)" : `prepare (${prep.fromCache}/5 cached)`);
  const models = [...meta.models].sort((a, b) => a.bit - b.bit);
  const st = new CaseState(meta, seg0.data as Uint8Array, prep.sparse);
  mark("case-state");

  // previously saved work replaces the model's starting planes
  const complete = [false, false, false, false];
  const heads: (Record<string, unknown> | null)[] = [null, null, null, null];
  status("checking Chronicle for saved work…");
  for (const m of models) {
    const proj = cfg.projects[m.anatomy];
    if (!proj) continue;
    const h = await headAnnotation(proj.project_id, caseId).catch(() => null);
    heads[m.bit] = h;
    if (!h) continue;
    complete[m.bit] = !!h.complete;
    if (h.cleared) st.muted[st.slotOf(m.bit)] = true;
    if (h.notes && !($("notes") as HTMLTextAreaElement).value) ($("notes") as HTMLTextAreaElement).value = String(h.notes);
    const segRef = h.seg_ref as { blob_id?: string; attachment?: string } | null;
    const blob = segRef?.blob_id;
    if (blob) {
      const att = segRef?.attachment ?? `${caseId}_${m.anatomy}.seg.nrrd`;
      const saved = await fetchTypedNrrd(`couch/${encodeURIComponent(blob)}/${encodeURIComponent(att)}`).catch(() => null);
      if (saved && saved.data.length === st.n) {
        const mask = 1 << m.bit, d = saved.data;
        for (let i = 0; i < st.n; i++) {
          const had = st.seg[i] & mask;
          if (d[i]) st.seg[i] |= had ? mask : (mask | NEW);
          else if (had) st.seg[i] &= ~mask;
        }
      }
    }
    for (const n of (h.nodes as never[] | undefined) ?? []) st.nodes.push(n);
  }
  // every save writes the WHOLE removed-false-positive mask (or null when there is none) into each
  // anatomy it saves, so the newest head is authoritative -- falling back to an older head's mask
  // would bring back removals that were restored since
  const rejHead = heads.filter(Boolean).sort((a, b) => String(b!.created_at).localeCompare(String(a!.created_at)))[0];
  if (rejHead && (rejHead.rejected_ref as { blob_id?: string } | null)?.blob_id) {
    const rr = rejHead.rejected_ref as { blob_id: string; attachment?: string };
    const rj = await fetchTypedNrrd(`couch/${encodeURIComponent(rr.blob_id)}/${encodeURIComponent(rr.attachment ?? `${caseId}_rejected.seg.nrrd`)}`).catch(() => null);
    if (rj && rj.data.length === st.n) for (let i = 0; i < st.n; i++) if (rj.data[i]) st.seg[i] |= REJ;
  }
  // the rulers: the same rule (every save writes the whole list, so the newest head has it)
  const isVec3 = (p: unknown): p is Vec3 => Array.isArray(p) && p.length === 3 && p.every((x) => Number.isFinite(x));
  const savedRulers: Ruler[] = ((rejHead?.rulers as unknown[] | undefined) ?? [])
    .filter((r): r is Ruler => !!r && typeof r === "object" && isVec3((r as Ruler).p1) && isVec3((r as Ruler).p2) && ORIENTS.includes((r as Ruler).plane))
    .map((r) => ({ n: +r.n || 0, name: String(r.name ?? "").slice(0, 60), p1: [...r.p1] as Vec3, p2: [...r.p2] as Vec3, plane: r.plane,
      created_at: String(r.created_at ?? ""), created_by: String(r.created_by ?? "") }));
  st.changedBoxes.length = 0;
  st.log("open", { case: caseId, app_version: APP_VERSION, resumed: heads.some(Boolean) });
  mark("saved-work");

  if (prep.ct.dims.join() !== st.dims.join()) { status(`CT dims ${prep.ct.dims} != payload ${st.dims}`, true); return; }

  status("uploading to GPU…");
  const gpu = await initDevice();
  const dev = gpu.device;
  mark("gpu-init");
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const srgb = (preferred + "-srgb") as GPUTextureFormat;
  const ctHalf = prep.ctHalf;                      // kept for the data probe's HU readout
  const ctTex = createCtTextureFromHalf(dev, ctHalf, st.dims);
  mark("gpu-ct");
  const labels = new LabelTexture(dev, st);
  mark("gpu-labels");
  const resid = new ResidualTexture(dev, st);
  mark("gpu-residual");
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
  slice.setLayerLUTs(null, iceLUT());
  slice.setWindowLevel(350, 40);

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
  const m = ijkToRAS;
  const ijkToRas = (p: number[]): Vec3 => [0, 1, 2].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]) as Vec3;
  const A = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
  const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  const inv = [
    [(A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det, (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det, (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det],
    [(A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det, (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det, (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det],
    [(A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det, (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det, (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det],
  ];
  const rasToIjkF = (r: Vec3): number[] => {
    const d = [r[0] - m[3], r[1] - m[7], r[2] - m[11]];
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
  const shown = (o: Orientation) => !max3d && (!maxView || o === maxView);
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
      // zoom in on the node being edited, else the last focus, else the axial centre
      const b = st.pending ? st.bbox(st.pending.voxels) : st.selection ? st.bbox(st.selection.voxels) : null;
      const box = b ?? focusBox;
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
  let edit: Edit | null = null;
  let brush: "none" | "paint" | "erase" = "none";
  let activeBit = models.find((x) => x.anatomy === "mediastinal")?.bit ?? 1;   // default anatomy for paint-from-scratch
  let candCode = codeOf(0.01);
  let candList: Candidate2[] = [];
  let candCur = -1;
  let heatOn = false;
  let removeMode = false;
  let overlaysHidden = false;
  let fillOpacity = 0.35;
  let activeView: Orientation = "axial";
  let unsaved = false;
  /** Flag size: nodes at least this big are listed as possible false positives (per-viewer setting). */
  let fpMl = 50;
  try { const v = +(localStorage.getItem("lnqa.fpMl") ?? ""); if (v > 0) fpMl = v; } catch { /* storage blocked */ }
  let largeList: LargeComp[] = [];
  let largeCur = -1;
  /** Residual display box not yet recomputed (only needed while the heat layer is on). */
  let residStale: { lo: number[]; hi: number[] } | null = null;
  /** Segmentations drawn as outlines only, no fill (per-viewer setting, o). */
  let outlineMode = false;
  try { outlineMode = localStorage.getItem("lnqa.outline") === "1"; } catch { /* storage blocked */ }
  /** Where the last click landed: b paints a new node from there. */
  let lastClick: { ijk: Vec3i; ras: Vec3 } | null = null;
  /** A shift+move jump: a cross at the point, for a moment, in every view it falls in. */
  let jumpMark: { ras: Vec3; until: number } | null = null;
  // rulers (c): drawn in ruler mode; an end or the line can be dragged in any mode but paint/erase
  const rulers: Ruler[] = savedRulers;
  let rulerSeq = rulers.reduce((m, r) => Math.max(m, r.n), 0);
  let rulerMode = false;
  let rulersDirty = false;
  /** The ruler last drawn, moved or picked in the list: what Delete removes when none is hovered. */
  let rulerSel: number | null = null;
  let rulerDraw: { o: Orientation; p1: Vec3; p2: Vec3; x0: number; y0: number; far: number } | null = null;
  let rulerEdit: { o: Orientation; n: number; end: 0 | 1 | 2; p1: Vec3; p2: Vec3; moved: boolean; from?: { at: Vec3; p1: Vec3; p2: Vec3 } } | null = null;
  let rulerHover: { o: Orientation; n: number; end: 0 | 1 | 2 } | null = null;
  /** This press belongs to a ruler (drawing one, or dragging one): it is not a click on a node. */
  let rulerConsumed = false;

  // ── drawing ──────────────────────────────────────────────────────────────────
  const staleResid = (b: { lo: number[]; hi: number[] }) => {
    residStale = residStale ? { lo: residStale.lo.map((v, a) => Math.min(v, b.lo[a])), hi: residStale.hi.map((v, a) => Math.max(v, b.hi[a])) } : b;
  };
  const flushResid = () => { if (heatOn && residStale) { resid.update(residStale.lo, residStale.hi); residStale = null; } };
  const residAll = () => { staleResid({ lo: [0, 0, 0], hi: st.dims.map((d) => d - 1) }); flushResid(); };
  const syncGpu = () => {
    const b = takeChangedBox(st);
    if (!b) return;
    labels.upload(b.lo, b.hi);
    // the residual display is masked by the labels: recompute it only when they changed, and only
    // while it is shown (a 4 L node's re-threshold must not recompute 4 models' residual every tick)
    if (st.residDirty) { staleResid(b); st.residDirty = false; }
    flushResid();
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
    const k = sliceIndex(o), n = st.dims[NORMAL_AXIS[o]];
    $("l-" + o).textContent = `${o} ${Math.min(n, Math.max(1, k + 1))} / ${n}`;
    if (!overlaysHidden) {
      if (edit && brush === "none") {         // where the node being edited is, in every view
        const p = slice.rasToView(o, off[o], edit.ras, c.width / c.height);
        drawCross(ctx, p.u * c.width, p.v * c.height, { color: "rgba(255,255,255,0.85)", size: 14, gap: 7 });
      }
      drawAnts(o, ctx, c.width, c.height);
      drawBrush(o, ctx, c.width, c.height);
    }
    drawJump(o, ctx, c.width, c.height);
    drawRulers(o, ctx, c.width, c.height);
  };

  // ── marching ants: the extent being set (a new node's, or an existing node's new threshold) ──
  // The node's original extent stays in its own colour (LabelTexture.adjusting); the extent the
  // slider sets is outlined by black-and-white dashes that crawl along it, in every view.
  type Ants = { g: unknown; k: number; a: number; a1: number; a2: number; lo1: number; lo2: number; loops: number[][] };
  const antsCache: Partial<Record<Orientation, Ants | null>> = {};
  let antsBox: { g: unknown; lo: Vec3i; hi: Vec3i } | null = null;
  let antsPhase = 0, antsTimer = 0;
  const antsOf = (o: Orientation): Ants | null => {
    const g = st.pending;
    if (!g || !g.count) return null;
    const a = NORMAL_AXIS[o], k = sliceIndex(o);
    const c = antsCache[o];
    if (c && c.g === g && c.k === k) return c;
    if (!antsBox || antsBox.g !== g) {
      const b = st.bbox(g.voxels);
      if (!b) return null;
      antsBox = { g, lo: b.lo, hi: b.hi };
    }
    const { lo, hi } = antsBox;
    const a1 = ((a + 1) % 3) as 0 | 1 | 2, a2 = ((a + 2) % 3) as 0 | 1 | 2;
    let loops: number[][] = [];
    if (k >= lo[a] && k <= hi[a]) {
      const w = hi[a1] - lo[a1] + 1, h = hi[a2] - lo[a2] + 1;
      const stride = [1, st.dims[0], st.dims[0] * st.dims[1]];
      const base = k * stride[a] + lo[a1] * stride[a1] + lo[a2] * stride[a2];
      const mask = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        const row = base + y * stride[a2];
        for (let x = 0; x < w; x++) if (st.seg[row + x * stride[a1]] & PREVIEW) mask[y * w + x] = 1;
      }
      loops = maskLoops(mask, w, h);
    }
    const res: Ants = { g, k, a, a1, a2, lo1: lo[a1], lo2: lo[a2], loops };
    antsCache[o] = res;
    return res;
  };
  const drawAnts = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    const c = antsOf(o);
    if (!c || !c.loops.length) return;
    // the slice plane maps voxel-corner coordinates to the screen affinely: three points give it
    const at = (cx: number, cy: number) => {
      const p = [0, 0, 0];
      p[c.a] = c.k; p[c.a1] = c.lo1 + cx - 0.5; p[c.a2] = c.lo2 + cy - 0.5;
      const q = slice.rasToView(o, off[o], ijkToRas(p), W / H);
      return [q.u * W, q.v * H];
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
    const dpr = W / Math.max(1, ov[o].clientWidth);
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
    if (!st.pending || !edit || overlaysHidden || document.hidden) { clearInterval(antsTimer); antsTimer = 0; return; }
    antsPhase = (antsPhase + 1) % 10;
    for (const o of ORIENTS) if (shown(o)) drawOverlay(o);
  };

  // ── jump: shift+move (no button) over a view or the 3D view moves the slices there ──────────
  const drawJump = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    if (!jumpMark || performance.now() > jumpMark.until) return;
    const q = slice.rasToView(o, off[o], jumpMark.ras, W / H);
    if (q.u < 0 || q.u > 1 || q.v < 0 || q.v > 1) return;
    drawCross(ctx, q.u * W, q.v * H, { color: "#5fd3ff", size: 16, gap: 5 });
  };
  const offscreen = (o: Orientation, ras: Vec3) => {
    const [w, h] = cssWH(o), q = slice.rasToView(o, off[o], ras, w / h);
    return q.u < 0.04 || q.u > 0.96 || q.v < 0.04 || q.v > 0.96;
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
    const at = (p: Vec3) => { const q = slice.rasToView(o, off[o], p, W / H); return [q.u * W, q.v * H] as const; };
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
      for (const [end, q] of [[1, a], [2, b]] as const) {
        const d = Math.hypot(q.u * w - px, q.v * h - py);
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
    rafPending = requestAnimationFrame(() => { rafPending = 0; syncGpu(); for (const o of ORIENTS) if (shown(o)) drawSlice(o); draw3d(); });
  };

  // ── 3D node preview ──────────────────────────────────────────────────────────
  const c3 = $("c3d") as HTMLCanvasElement;
  const cx3 = c3.getContext("webgpu") as GPUCanvasContext;
  cx3.configure({ device: dev, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
  const scene = new SceneRenderer(gpu, srgb);
  let field: ImageField | null = null;
  /** The 3D view's crop of the label volume: box origin, sampled dims and sampling stride (1 for
   *  node-sized boxes; >1 only for a huge node so the WHOLE node is always shown, never clipped). */
  let crop: { lo: Vec3i; dims: Vec3i; stride: number } | null = null;
  const cam = framedCamera([0, 0, 0], 20);
  attachCameraControls(c3, cam, { onChange: () => draw3d() });
  // shift+move (no button): the slices jump to the point under the pointer on the 3D surface
  // (Slicer's volume pick: where the ray's opacity reaches 50 %). One pick at a time, always the
  // latest pointer position.
  let picking = false, pickNext: [number, number] | null = null;
  const pick3d = async (u: number, v: number) => {
    if (picking) { pickNext = [u, v]; return; }
    picking = true;
    try {
      const p = await scene.pick(u, v);
      if (p && edit) jumpSlices(p, "3d");
    } catch (err) { console.warn("3D pick failed", err); }
    finally {
      picking = false;
      if (pickNext) { const [a, b] = pickNext; pickNext = null; void pick3d(a, b); }
    }
  };
  c3.addEventListener("pointermove", (e) => {
    if (!e.shiftKey || e.buttons !== 0 || !edit || !field) return;
    const r = c3.getBoundingClientRect();
    void pick3d((e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  });
  c3.addEventListener("dblclick", (e) => { e.preventDefault(); setMax3d(!max3d); });
  const lut3d = (rgb: number[]) => {
    const l = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      const o = i * 4;
      if (i >= 170) { l[o] = rgb[0]; l[o + 1] = rgb[1]; l[o + 2] = rgb[2]; l[o + 3] = 230; }
      else if (i >= 60) { l[o] = 140; l[o + 1] = 150; l[o + 2] = 170; l[o + 3] = 22; }
    }
    return l;
  };
  const fill3d = () => {
    if (!crop || !field || !edit) return;
    // the node outgrew the 3D crop: rebuild it around the whole node (no clipped edges in 3D either)
    const nb = nodeBox();
    if (nb && [0, 1, 2].some((a) => nb.lo[a] < crop!.lo[a] || nb.hi[a] > crop!.lo[a] + (crop!.dims[a] - 1) * crop!.stride)) {
      focus3d(edit.seed, anatColor(edit.bit));
      return;
    }
    const [bx, by, bz] = crop.dims, sd = crop.stride, out = new Uint8Array(bx * by * bz);
    // while re-thresholding an existing node, its PREVIEW is the node (SEL alone = being dropped)
    const adj = labels.adjusting;
    const nodeMask = (1 << edit.bit) | PREVIEW | SEL;
    const [dx, dy] = st.dims, [lx, ly, lz] = crop.lo;
    for (let z = 0; z < bz; z++) for (let y = 0; y < by; y++) {
      const row = ((lz + z * sd) * dy + (ly + y * sd)) * dx + lx, o = (z * by + y) * bx;
      for (let x = 0; x < bx; x++) {
        const v = st.seg[row + x * sd];
        const inNode = adj ? (v & PREVIEW) !== 0 : (v & nodeMask) !== 0;
        out[o + x] = inNode ? 255 : (v & ANAT_MASK) && !(adj && (v & SEL)) ? 120 : 0;
      }
    }
    field.updateSlab(0, out, bz);
  };
  /** The node's bbox for the 3D view (the preview while one is shown). */
  const nodeBox = () => {
    const vox = st.pending && st.pending.count ? st.pending.voxels : st.selection ? st.selection.voxels : null;
    if (!vox || !vox.length) return null;
    return st.bbox(vox);           // tight (a grow's own box can be its search window)
  };
  const focus3d = (center: Vec3i, color: number[]) => {
    const nb = nodeBox();
    const half = st.spacing.map((s) => Math.ceil(36 / s));
    const pad = st.spacing.map((s) => Math.ceil(15 / s));
    const lo = center.map((c, a) => Math.max(0, Math.min(c - half[a], nb ? nb.lo[a] - pad[a] : c))) as Vec3i;
    const hi = center.map((c, a) => Math.min(st.dims[a] - 1, Math.max(c + half[a], nb ? nb.hi[a] + pad[a] : c))) as Vec3i;
    const full = [0, 1, 2].map((a) => hi[a] - lo[a] + 1);
    // the crop is refilled on every slider tick: sample a huge node (keeping all of it in view)
    const stride = Math.max(1, Math.ceil(Math.cbrt((full[0] * full[1] * full[2]) / 6e6)));
    const dims = full.map((d) => Math.ceil(d / stride)) as Vec3i;
    crop = { lo, dims, stride };
    const sub = [...m];
    for (let r = 0; r < 3; r++) {
      sub[r * 4 + 3] = m[r * 4] * lo[0] + m[r * 4 + 1] * lo[1] + m[r * 4 + 2] * lo[2] + m[r * 4 + 3];
      for (let c = 0; c < 3; c++) sub[r * 4 + c] = m[r * 4 + c] * stride;
    }
    field?.destroy();
    field = new ImageField(dev, new Uint8Array(dims[0] * dims[1] * dims[2]), dims as Vec3, st.spacing.map((v) => v * stride) as Vec3, lut3d(color), {
      clim: [0, 255], ijkToRAS: sub, opacityUnitDistance: Math.min(...st.spacing), shade: [0.3, 0.7, 0.4, 24],
    });
    scene.build([field]);
    scene.setBackground(0.02, 0.03, 0.05);
    // frame the camera on the whole node (or the seed), so nothing is clipped by the near plane
    const fb = nb ?? { lo: center, hi: center };
    const cRas = ijkToRas([0, 1, 2].map((a) => (fb.lo[a] + fb.hi[a]) / 2));
    const radius = Math.max(15, 0.5 * Math.hypot(...[0, 1, 2].map((a) => (fb.hi[a] - fb.lo[a] + 1) * st.spacing[a])));
    const fc = framedCamera(cRas, radius);
    cam.position = fc.position; cam.focalPoint = fc.focalPoint; cam.viewUp = fc.viewUp;
    fill3d();
  };
  const draw3d = () => {
    if (!edit || !field) return;
    fit(c3);
    scene.setCamera(cam.position, cam.focalPoint, cam.viewUp, cam.viewAngle, c3.width, c3.height);
    scene.renderToView(cx3.getCurrentTexture().createView({ format: srgb }), c3.width, c3.height);
  };

  // ── heat (optional layer, at the candidate threshold) ───────────────────────
  const applyHeat = () => {
    flushResid();
    const [w, l] = resid.windowLevel(candCode);
    slice.setForeground(resid.tex, resid.p2t, w, l, heatOn && !overlaysHidden ? 0.9 : 0, 2);
  };

  // ── node panel + banner ──────────────────────────────────────────────────────
  const extSlider = $("extent") as HTMLInputElement;
  extSlider.max = String(TICKS);
  const banner = $("mode-banner");
  const anatName = (bit: number) => models[st.slotOf(bit)].anatomy;
  const anatColor = (bit: number) => models[st.slotOf(bit)].color;
  const nodeVoxels = () => st.pending ? st.pending.count : st.selection ? st.selection.voxels.length : 0;
  const renderEdit = () => {
    document.body.classList.toggle("editing", !!edit);
    document.body.classList.toggle("brush", brush !== "none");
    $("b-paint").classList.toggle("on", brush === "paint");
    $("b-erase").classList.toggle("on", brush === "erase");
    document.body.classList.toggle("removing", removeMode);
    document.body.classList.toggle("ruler", rulerMode);
    banner.classList.toggle("remove", removeMode && !edit);
    banner.classList.toggle("ruler", rulerMode && !edit);
    $("b-remove-mode").classList.toggle("on", removeMode);
    for (const id of ["b-ruler", "b-ruler2"]) $(id).classList.toggle("on", rulerMode);
    if (!edit) {
      if (max3d) setMax3d(false);                    // the 3D view shows the node being edited only
      banner.style.borderColor = "";
      if (rulerMode) {
        banner.style.display = "block";
        banner.innerHTML = `<b>RULER</b> · drag across a node in any view to measure it · drag an end to adjust it ·
          <kbd>c</kbd> / <kbd>esc</kbd> stop measuring`;
      } else if (removeMode) {
        banner.style.display = "block";
        banner.innerHTML = `<b>REMOVE MODE</b> · click a node to remove it as a false positive (a fused node is split along the
          probability valley) · <kbd>u</kbd> undo · <kbd>r</kbd> / <kbd>esc</kbd> leave remove mode`;
      } else banner.style.display = "none";
      return;
    }
    const e = edit, col = anatColor(e.bit), sw = `<span class="sw" style="background:${hex(col)}"></span>`;
    const what = e.kind === "existing" ? "ADJUSTING NODE" : e.kind === "paint" ? "PAINTING A NEW NODE" : "ADDING A NODE";
    $("node-title").innerHTML = `${what} ${sw} ${anatName(e.bit)}`;
    const chips = $("node-anat");
    chips.innerHTML = "";
    for (const md of models) {
      const b = document.createElement("button");
      b.innerHTML = `<span class="sw" style="background:${hex(md.color)}"></span> ${md.bit + 1} ${md.anatomy}`;
      b.classList.toggle("on", md.bit === e.bit);
      b.onclick = () => setAnatomy(md.bit);
      chips.appendChild(b);
    }
    const vox = nodeVoxels();
    const g = st.pending;
    const capped = g && g.capped;
    const ml = vox * st.voxelMl;
    const big = ml >= fpMl;
    const kept = e.kind === "existing" && nodeKept();
    $("ext-value").textContent = e.m >= 0 && !e.locked ? `p ≥ ${fmtP(pLo(e.code))}` : "—";
    $("ext-size").textContent = vox ? `${(vox * st.voxelMl).toFixed(2)} mL` : "";
    extSlider.disabled = e.locked || e.m < 0;
    const sizeNote = e.kind !== "existing" || !big ? ""
      : kept ? `<br><span class="kept">✓ kept as a true positive</span> <span class="muted">(${ml.toFixed(0)} mL · <kbd>k</kbd> takes it back)</span>`
      : `<br><span class="check">⚠ ${ml.toFixed(0)} mL ≥ the ${fmtMl(fpMl)} flag size: listed as a possible false positive.</span>
         <span class="muted">If it is real (e.g. a bulky nodal mass) <b>Keep</b> it (<kbd>k</kbd>); otherwise Remove node.</span>`;
    $("ext-note").innerHTML = (e.m < 0 && e.kind === "existing" ? "No model probability in this node — paint (b) / erase (e) to change it."
      : e.m < 0 ? "No model probability here — paint the node (b) and pick its anatomy above."
      : e.locked ? "Extent locked after painting/erasing (Cancel reverts this node)."
      : capped ? `<span class="warn">⚠ stopped at ${(vox / 1e6).toFixed(1)} M voxels — it is leaking; raise the threshold</span>`
      : big && e.kind !== "existing" ? `<span class="warn">⚠ ${ml.toFixed(0)} mL — probably leaking into neighbouring tissue; raise the threshold</span>`
      : `model peak here p ${fmtP(pLo(e.peak))} · drag until the dashed outline matches the node` +
        (e.kind === "existing" ? " (the colour shows the node as it was)" : "")) + sizeNote;
    ($("b-remove") as HTMLButtonElement).style.display = e.kind === "existing" ? "" : "none";
    const kb = $("b-keep") as HTMLButtonElement;
    kb.style.display = e.kind === "existing" ? "" : "none";
    kb.classList.toggle("on", kept);
    kb.innerHTML = kept ? "Kept ✓ <kbd>k</kbd>" : "Keep: true positive <kbd>k</kbd>";
    banner.style.display = "block";
    banner.style.borderColor = hex(brighter(col));
    const adjustingNow = e.kind === "existing" && labels.adjusting;
    banner.innerHTML = brush !== "none"
      // a brush is on: say so loudly, and how to get out of it
      ? `<b>${brush === "paint" ? "PAINTING" : "ERASING"}</b> ${sw} ${anatName(e.bit)} · click or drag in a view to ${brush} ·
         <kbd>${brush === "paint" ? "b" : "e"}</kbd> or <kbd>esc</kbd> stop ${brush === "paint" ? "painting" : "erasing"} · <kbd>⏎</kbd> done`
      : `<b>${what}</b> ${sw} ${anatName(e.bit)}${vox ? ` · ${(vox * st.voxelMl).toFixed(2)} mL` : ""} ·
      ${adjustingNow ? "<span class=\"ants\">dashes</span> = new extent, colour = as it was · " : e.m >= 0 && !e.locked ? "drag the <b>extent</b> slider · " : ""}<kbd>b</kbd> paint · <kbd>e</kbd> erase ·
      <kbd>⏎</kbd> done · <kbd>esc</kbd> cancel${isWhole() ? " · <kbd>z</kbd> zoom in" : ""}`;
  };

  const fmtMl = (v: number) => `${v < 10 ? v.toFixed(1) : Math.round(v)} mL`;
  const setAdjusting = (on: boolean) => { if (labels.adjusting !== on) { labels.adjusting = on; labels.writePalette(); } };
  /** Is the node being edited one the annotator kept (from the last large-output labelling)? */
  const nodeKept = () => {
    const e = edit;
    if (!e) return false;
    const i = st.index(...e.seed);
    return !!(st.componentAt(e.bit, i)?.kept);
  };

  // ── edit actions ─────────────────────────────────────────────────────────────
  const markUnsaved = () => {
    if (!canWrite) { $("save-state").textContent = "view only — changes are not saved"; return; }
    unsaved = true; $("save-state").textContent = "unsaved changes"; ($("save-state") as HTMLElement).style.color = "#ffcc33";
  };
  const growNew = (code: number) => {
    const e = edit!;
    e.code = Math.min(code, e.peak);
    const g = st.growUnbounded(e.m, e.seed, e.code, { passBit: e.bit, allowRej: e.source === "click" });
    g.bit = e.bit;
    st.showPreview(g);
    fill3d();
  };
  const begin = (e: Edit) => {
    removeMode = false;
    rulerMode = false;
    edit = e;
    labels.previewColor = anatColor(e.bit); labels.writePalette();
    focus3d(e.seed, anatColor(e.bit));
    if (e.m >= 0) extSlider.value = String(codeToSlider(e.code, TICKS, SLIDER_LO_P));
    st.log("edit-start", { kind: e.kind, source: e.source, bit: e.bit, model: e.m >= 0 ? models[e.m].model : null, seed: e.seed, code: e.code });
  };
  /** Click on an unlabelled spot (or a candidate): grow from the strongest model there. */
  const startNew = (ijk: Vec3i, ras: Vec3, fromView: Orientation | null, cand?: Candidate2) => {
    finishEdit();
    jumpTo(ras, fromView ? ORIENTS.filter((o) => o !== fromView) : ORIENTS);
    recenter(ras, fromView ?? undefined);
    const depth = st.undoDepth();
    if (cand) {
      const seedBit = st.bitAt(st.index(...cand.peakIjk));
      begin({ kind: "new", bit: seedBit >= 0 ? seedBit : models[cand.model].bit, m: cand.model, seed: cand.peakIjk, ras,
        peak: cand.peak, code: Math.min(candCode, cand.peak), locked: false, source: "candidate", undoDepth: depth, changed: false });
      focusBox = { lo: cand.lo, hi: cand.hi };
      growNew(edit!.code);
    } else {
      const s = st.snap(ijk, 3, false, true);
      if (!s) {
        // nothing to grow from. The other views have jumped here; painting is a deliberate step
        // (b), never automatic: a click on background tissue must not leave every later click painting.
        st.log("no-signal", { ijk });
        toast("No model probability here — press b to paint a new node here.");
      } else {
        begin({ kind: "new", bit: models[s.m].bit, m: s.m, seed: s.seed, ras, peak: s.code, code: Math.min(candCode, s.code),
          locked: false, source: "click", undoDepth: depth, changed: false });
        growNew(edit!.code);
      }
    }
    renderEdit(); drawAll();
  };
  /** ⌥-click on a segmented node: adjust it. */
  const startExisting = (i: number, ijk: Vec3i, ras: Vec3, fromView: Orientation | null) => {
    finishEdit();
    const depth = st.undoDepth();
    if (!st.select(i, ijk)) return;
    jumpTo(ras, fromView ? ORIENTS.filter((o) => o !== fromView) : ORIENTS);
    recenter(ras, fromView ?? undefined);
    const s = st.selection!;
    const slot = st.slotOf(s.bit);
    const peak = st.sparse[slot].get(st.index(...s.seed));
    // a node with no model probability (painted by hand) can only be painted / erased
    begin({ kind: "existing", bit: s.bit, m: peak > 0 ? slot : -1, seed: s.seed, ras, peak,
      code: codeOf(0.5), locked: peak <= 0, source: "existing", undoDepth: depth, changed: false });
    renderEdit(); drawAll();
  };
  const finishEdit = () => {
    if (!edit) return;
    endPaint();                                      // a stroke still open belongs to this edit
    const e = edit;
    if (st.pending) {
      const rec = e.kind === "existing" ? st.commitAdjust() : st.commitPending();
      if (rec) {
        e.changed = true;
        toast(`${e.kind === "existing" ? "adjusted" : "added"} ${rec.anatomy} node · ${rec.ml.toFixed(2)} mL — u to undo`);
      }
    }
    setAdjusting(false);
    st.clearSelection();
    st.log("edit-done", { kind: e.kind, bit: e.bit, code: e.code, locked: e.locked, changed: e.changed });
    edit = null; brush = "none";
    if (e.changed) { markUnsaved(); refreshAfterEdit(); renderAnat(); }
    renderEdit(); drawAll();
  };
  const cancelEdit = () => {
    if (!edit) return;
    endPaint();                                      // close an open stroke so it is reverted too
    const e = edit;
    st.showPreview(null);
    setAdjusting(false);
    st.clearSelection();
    let reverted = 0;
    while (st.undoDepth() > e.undoDepth && st.undoLast()) reverted++;
    if (reverted) residAll();
    st.log("edit-cancel", { kind: e.kind, reverted });
    edit = null; brush = "none";
    if (reverted) { refreshAfterEdit(); renderAnat(); }
    renderEdit(); drawAll();
  };
  /** Before the first paint/erase stroke: commit the threshold preview and lock the extent. */
  const lockForBrush = () => {
    const e = edit;
    if (!e || e.locked) return;
    if (st.pending) { if (e.kind === "existing") st.commitAdjust(); else st.commitPending(); e.changed = true; }
    setAdjusting(false);
    st.clearSelection();
    e.locked = true;
    renderEdit();
  };
  const setBrush = (b: typeof brush) => {
    endPaint();
    if (b !== "none" && !edit) {
      // painting a new node from scratch, in the default anatomy, where the last click was (else the
      // middle of the axial view); the first dab moves the node's centre to where it is painted
      let at = lastClick;
      if (!at) {
        const [w, h] = cssWH("axial");
        const ras = slice.viewToRas("axial", off.axial, 0.5, 0.5, w / h);
        at = { ijk: rasToIjk(ras), ras };
      }
      begin({ kind: "paint", bit: activeBit, m: -1, seed: at.ijk, ras: at.ras, peak: 0, code: 0, locked: true,
        source: "click", undoDepth: st.undoDepth(), changed: false });
    }
    if (b !== "none") rulerMode = false;
    brush = b;
    st.log("brush", { brush: b });
    renderEdit(); drawAll();
  };
  const setAnatomy = (bit: number) => {
    const e = edit;
    if (!e) { activeBit = bit; toast(`paint anatomy: ${anatName(bit)}`); return; }
    if (e.bit === bit) return;
    if (e.kind === "existing" || e.locked) {
      // apply a pending re-threshold first, then move the node's voxels to the other anatomy
      if (e.kind === "existing" && st.pending) { st.commitAdjust(); setAdjusting(false); }
      if (st.selection) st.reassignSelection(bit);
      else {
        const i = st.index(...e.seed);
        if (st.seg[i] & (1 << e.bit)) { st.select(i, e.seed); st.reassignSelection(bit); st.clearSelection(); }
      }
      e.changed = true;
    }
    e.bit = bit; activeBit = bit;
    labels.previewColor = anatColor(bit); labels.writePalette();
    if (e.kind !== "existing" && !e.locked && e.m >= 0) growNew(e.code);
    focus3d(e.seed, anatColor(bit));
    st.log("anatomy", { bit });
    renderEdit(); drawAll();
  };
  // one re-grow at a time, always with the slider's LATEST value (a drag never queues up stale grows)
  let extScheduled = false;
  extSlider.addEventListener("input", () => {
    if (extScheduled) return;
    extScheduled = true;
    setTimeout(() => { extScheduled = false; applyExtent(); }, 0);
  });
  const applyExtent = () => {
    const e = edit;
    if (!e || e.locked || e.m < 0) return;
    const code = sliderToCode(+extSlider.value, TICKS, SLIDER_LO_P);
    if (e.kind === "existing") {
      // a preview of the new extent; the node changes on Done / paint / anatomy change
      const g = st.rethreshold(code);
      if (g) { e.code = g.code; setAdjusting(true); }
    } else growNew(code);
    fill3d(); renderEdit(); drawAll();
  };
  extSlider.addEventListener("change", () => { if (edit) st.log("extent", { code: edit.code, p: pLo(edit.code) }); extSlider.blur(); });

  const removeAt = (ijk: Vec3i) => {
    const i = st.index(...ijk);
    const rec = st.removeAt(i, ijk);
    if (!rec) return;
    toast(rec.split
      ? `removed ${rec.ml.toFixed(2)} mL of a fused ${rec.anatomy} node (kept ${(rec.kept * st.voxelMl).toFixed(2)} mL) — u to undo`
      : `removed ${rec.anatomy} node (${rec.ml.toFixed(2)} mL) as a false positive — u to undo`);
    markUnsaved(); refreshAfterEdit(); renderAnat(); drawAll();
  };
  const undo = () => {
    endPaint();
    if (edit && st.undoDepth() <= edit.undoDepth) { cancelEdit(); return; }
    const lab = st.undoLast();
    if (!lab) { toast("nothing to undo"); return; }
    residAll();
    toast(`undone: ${lab}`); markUnsaved(); refreshAfterEdit(); renderAnat(); renderEdit(); drawAll();
  };
  const clearAnat = (bit: number) => {
    const ml = st.anatomyMl()[bit];
    if (ml > 5 && !confirm(`Clear all ${anatName(bit)} (${ml.toFixed(1)} mL) for this case? The whole anatomy becomes a true negative.`)) return;
    finishEdit();
    st.clearAnatomy(bit);
    residAll();
    toast(`${anatName(bit)} cleared (true negative) — u to undo`);
    markUnsaved(); refreshAfterEdit(); renderAnat(); drawAll();
  };

  // ── clicks ───────────────────────────────────────────────────────────────────
  const handleClick = (o: Orientation | null, ijk: Vec3i, ras: Vec3, alt: boolean) => {
    if (!st.inside(...ijk)) return;
    const i = st.index(...ijk);
    lastClick = { ijk, ras };
    st.log("click", { view: o, ijk, alt, editing: !!edit });
    if (removeMode) {
      if (st.seg[i] & ANAT_MASK) removeAt(ijk); else toast("Nothing segmented here — remove mode only removes nodes (r to leave).");
      return;
    }
    if (edit) {
      // a click inside the node being edited does nothing; anywhere else finishes it first
      if (st.seg[i] & (PREVIEW | SEL)) return;
      finishEdit();
    }
    if (st.seg[i] & ANAT_MASK) { startExisting(i, ijk, ras, o); return; }
    void alt;
    startNew(ijk, ras, o);
  };

  // ── candidates ───────────────────────────────────────────────────────────────
  const candSlider = $("cand-slider") as HTMLInputElement;
  candSlider.max = String(TICKS);
  let candTimer = 0;
  const refreshCandidates = () => {
    clearTimeout(candTimer);
    $("cand-count").textContent = "…";
    candTimer = setTimeout(() => {
      const t = performance.now();
      const minMl = +($("cand-min") as HTMLInputElement).value || 0, maxMl = +($("cand-max") as HTMLInputElement).value || 1e9;
      const r = st.candidatesAt(candCode, minMl, maxMl, 0.5);
      candList = r.list;
      candCur = -1;
      $("cand-count").textContent = r.tooMany ? `>${(r.entries / 1e6).toFixed(1)}M voxels — raise the threshold`
        : `${candList.length} · ${Math.round(performance.now() - t)} ms`;
      const body = $("cand-body");
      body.innerHTML = "";
      candList.slice(0, 150).forEach((cd, k) => {
        const md = models[cd.model];
        const tr = document.createElement("tr");
        tr.title = `${md.anatomy} model · peak p ${fmtP(pLo(cd.peak))} · ${cd.ml.toFixed(2)} mL · ` +
          (cd.overlap ? `contains a labelled node (Dice ${cd.dice.toFixed(2)}): the 0.5 cut may under-segment it` : "nothing labelled here yet");
        tr.innerHTML = `<td class="muted">${k + 1}</td><td><span class="sw" style="background:${hex(md.color)}"></span> ${md.anatomy.slice(0, 5)}</td>
          <td style="text-align:right">p ${fmtP(pLo(cd.peak))}</td><td style="text-align:right">${cd.ml.toFixed(2)} mL</td>
          <td style="text-align:right">${cd.overlap ? `<span class="muted">grows</span> ${cd.dice.toFixed(2)}` : "<b>new</b>"}</td>`;
        tr.onclick = () => gotoCandidate(k);
        body.appendChild(tr);
      });
    }, 300);
  };
  const gotoCandidate = (k: number) => {
    if (!candList.length) return;
    candCur = (k + candList.length) % candList.length;
    const cd = candList[candCur];
    document.querySelectorAll("#cand-body tr").forEach((tr, j) => tr.classList.toggle("cur", j === candCur));
    const row = document.querySelector("#cand-body tr.cur") as HTMLElement | null, list = $("cands");
    if (row && (row.offsetTop < list.scrollTop || row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight)) {
      list.scrollTop = row.offsetTop - list.clientHeight / 2;
    }
    st.log("candidate", { k: candCur, peak: cd.peak, ijk: cd.peakIjk, model: models[cd.model].model, dice: cd.dice });
    const keep = candCur;
    startNew(cd.peakIjk, ijkToRas(cd.peakIjk), null, cd);
    candCur = keep;
  };
  const showCandThr = () => { $("cand-thr").textContent = fmtP(pLo(candCode)); };
  candSlider.addEventListener("input", () => {
    candCode = sliderToCode(+candSlider.value, TICKS, SLIDER_LO_P);
    showCandThr(); applyHeat(); refreshCandidates(); drawAll();
  });
  candSlider.addEventListener("change", () => { st.log("candidate-threshold", { code: candCode }); candSlider.blur(); });
  ($("cand-min") as HTMLInputElement).onchange = () => refreshCandidates();
  ($("cand-max") as HTMLInputElement).onchange = () => refreshCandidates();

  // ── large outputs: possible false positives, until kept or removed ─────────────
  const fpSlider = $("fp-ml") as HTMLInputElement;
  const FP_LO = 5, FP_HI = 5000;                       // log scale, mL
  const fpToSlider = (v: number) => Math.round((Math.log(v / FP_LO) / Math.log(FP_HI / FP_LO)) * +fpSlider.max);
  const sliderToFp = (t: number) => { const v = FP_LO * (FP_HI / FP_LO) ** (t / +fpSlider.max); return v < 10 ? +v.toFixed(1) : v < 100 ? Math.round(v) : Math.round(v / 5) * 5; };
  let largeTimer = 0;
  const refreshLarge = (now = false) => {
    clearTimeout(largeTimer);
    const run = () => {
      largeList = st.largeComponents(fpMl);
      renderLarge();
      if (edit) renderEdit();
    };
    if (now) run(); else largeTimer = setTimeout(run, 350);
  };
  const refreshAfterEdit = () => { refreshCandidates(); refreshLarge(); };
  const unreviewed = (bit?: number) => largeList.filter((l) => !l.kept && !l.removed && (bit === undefined || l.bit === bit));
  const renderLarge = () => {
    $("fp-ml-v").textContent = fmtMl(fpMl);
    const open = unreviewed();
    const nKept = largeList.filter((l) => l.kept).length, nRm = largeList.filter((l) => l.removed).length;
    const tally = [nKept ? `${nKept} kept` : "", nRm ? `${nRm} removed` : ""].filter(Boolean).join(" · ");
    $("large-count").textContent = largeList.length ? [`${open.length} to check`, tally].filter(Boolean).join(" · ") : "none";
    const fl = $("flags");
    fl.classList.toggle("ok", !open.length);
    fl.innerHTML = open.length ? `⚠ ${open.length} large output${open.length > 1 ? "s" : ""} to check (≥ ${fmtMl(fpMl)}): ` +
        open.slice(0, 3).map((l) => `${short(anatName(l.bit))} ${fmtMl(l.ml)}`).join(", ") + (open.length > 3 ? " …" : "")
      : largeList.length ? `✓ large outputs reviewed (${tally})` : "";
    fl.title = open.length ? "click: go to the next one" : "";
    const body = $("large-body");
    body.innerHTML = "";
    largeList.forEach((l, k) => {
      const md = models[st.slotOf(l.bit)];
      const tr = document.createElement("tr");
      tr.classList.toggle("cur", k === largeCur);
      tr.title = `${md.anatomy} · ${l.ml.toFixed(1)} mL · ` + (l.removed ? "removed as a false positive — restore it if it is real"
        : l.kept ? "kept as a true positive" : "not reviewed: keep it if it is real, else remove it");
      tr.innerHTML = `<td><span class="sw" style="background:${hex(md.color)}"></span> ${short(md.anatomy)}</td>
        <td style="text-align:right">${fmtMl(l.ml)}</td>
        <td>${l.removed ? '<span class="rm">✗ removed</span>' : l.kept ? '<span class="kept">✓ kept</span>' : '<span class="check">⚠ check</span>'}</td>
        <td style="text-align:right">${l.removed ? `<button data-restore="${k}" title="put it back as ${md.anatomy} (a true positive after all)">restore</button>`
          : `<button data-keep="${k}">${l.kept ? "un-keep" : "keep"}</button> <button data-rm="${k}">remove</button>`}</td>`;
      tr.onclick = (ev) => { if (!(ev.target as HTMLElement).closest("button")) gotoLarge(k); };
      body.appendChild(tr);
    });
    body.querySelectorAll<HTMLButtonElement>("button[data-keep]").forEach((b) => b.onclick = () => { b.blur(); keepLarge(+b.dataset.keep!); });
    body.querySelectorAll<HTMLButtonElement>("button[data-rm]").forEach((b) => b.onclick = () => { b.blur(); removeLarge(+b.dataset.rm!); });
    body.querySelectorAll<HTMLButtonElement>("button[data-restore]").forEach((b) => b.onclick = () => { b.blur(); restoreLarge(+b.dataset.restore!); });
  };
  /** Frame a large output and open it in the node editor. */
  const gotoLarge = (k: number) => {
    if (!largeList.length) return;
    largeCur = (k + largeList.length) % largeList.length;
    const l = largeList[largeCur];
    st.log("large-goto", { k: largeCur, bit: l.bit, ml: l.ml, rep: l.rep });
    finishEdit();
    setRemoveMode(false);
    frameBox(l.lo, l.hi, 0.15);
    if (l.removed) toast(`removed as a false positive (${fmtMl(l.ml)}) — restore it from the list if it is real`);
    else startExisting(st.index(...l.rep), l.rep, ijkToRas(l.rep), null);
    renderLarge(); drawAll();
  };
  const setKept = (bit: number, i: number, keep: boolean) => {
    const rec = st.setKept(bit, i, keep);
    if (!rec) return;
    toast(keep ? `kept ${rec.anatomy} node (${rec.ml.toFixed(0)} mL) as a true positive — u to undo` : `${rec.anatomy} node is no longer marked as kept`);
    markUnsaved(); refreshLarge(true); renderAnat(); drawAll();
  };
  const keepLarge = (k: number) => {
    const l = largeList[k];
    if (!l) return;
    if (edit) finishEdit();
    setKept(l.bit, st.index(...l.rep), !l.kept);
  };
  const removeLarge = (k: number) => {
    const l = largeList[k];
    if (!l) return;
    if (edit) finishEdit();
    const rec = st.deleteAt(st.index(...l.rep), l.rep);
    if (!rec) return;
    toast(`removed ${rec.anatomy} node (${rec.ml.toFixed(0)} mL) as a false positive — u to undo`);
    markUnsaved(); refreshAfterEdit(); renderAnat(); drawAll();
  };
  const restoreLarge = (k: number) => {
    const l = largeList[k];
    if (!l || !l.removed) return;
    if (edit) finishEdit();
    const rec = st.restoreAt(st.index(...l.rep), l.bit);
    if (!rec) return;
    toast(`restored ${rec.anatomy} node (${fmtMl(rec.ml)}) as a true positive — u to undo`);
    markUnsaved(); refreshCandidates(); refreshLarge(true); renderAnat(); drawAll();
  };
  /** k in the node editor: keep / un-keep the node being edited (finishes the edit). */
  const keepNode = () => {
    const e = edit;
    if (!e || e.kind !== "existing") { toast("click a node first — k keeps it as a true positive"); return; }
    const was = nodeKept();
    finishEdit();
    const i = st.index(...e.seed);
    if (!(st.seg[i] & (1 << e.bit))) { toast("the node is gone (its extent no longer covers its seed)"); return; }
    setKept(e.bit, i, !was);
  };
  fpSlider.addEventListener("input", () => {
    fpMl = sliderToFp(+fpSlider.value);
    $("fp-ml-v").textContent = fmtMl(fpMl);
    refreshLarge();
  });
  fpSlider.addEventListener("change", () => {
    try { localStorage.setItem("lnqa.fpMl", String(fpMl)); } catch { /* storage blocked */ }
    st.log("fp-size", { ml: fpMl });
    refreshLarge(true);
    fpSlider.blur();
  });
  $("flags").onclick = () => {
    const open = unreviewed();
    if (!open.length) return;
    const nxt = largeList.findIndex((l, j) => !l.kept && j > largeCur);
    gotoLarge(nxt >= 0 ? nxt : largeList.indexOf(open[0]));
  };

  // ── segmentations table ──────────────────────────────────────────────────────
  const anatBody = $("anat-body");
  const renderAnat = () => {
    const ml = st.anatomyMl();
    anatBody.innerHTML = "";
    for (const md of models) {
      const tr = document.createElement("tr");
      const muted = st.muted[st.slotOf(md.bit)];
      tr.innerHTML = `<td><span class="sw" style="background:${hex(md.color)}"></span></td>
        <td><label><input type="checkbox" ${labels.visible[md.bit] ? "checked" : ""} data-vis="${md.bit}"> ${md.anatomy}</label></td>
        <td style="text-align:right">${ml[md.bit].toFixed(1)} mL${muted ? " <span class='muted'>(TN)</span>" : ""}</td>
        <td><button data-clear="${md.bit}" title="⇧${md.bit + 1}: the whole anatomy is a true negative">clear</button></td>
        <td><input type="checkbox" title="every ${md.anatomy} node in this scan is labeled" data-complete="${md.bit}" ${complete[md.bit] ? "checked" : ""}></td>`;
      anatBody.appendChild(tr);
    }
    anatBody.querySelectorAll<HTMLInputElement>("input[data-vis]").forEach((el) => el.onchange = () => {
      labels.visible[+el.dataset.vis!] = el.checked; labels.writePalette(); el.blur(); drawAll();
    });
    anatBody.querySelectorAll<HTMLButtonElement>("button[data-clear]").forEach((el) => el.onclick = () => clearAnat(+el.dataset.clear!));
    anatBody.querySelectorAll<HTMLInputElement>("input[data-complete]").forEach((el) => el.onchange = () => {
      if (el.checked && !confirmLarge([+el.dataset.complete!])) { el.checked = false; el.blur(); return; }
      complete[+el.dataset.complete!] = el.checked; st.dirty.add(+el.dataset.complete!);
      st.log("complete", { bit: +el.dataset.complete!, value: el.checked }); markUnsaved(); el.blur();
      ($("all-complete") as HTMLInputElement).checked = complete.every(Boolean);
    });
    ($("all-complete") as HTMLInputElement).checked = complete.every(Boolean);
  };
  /** Marking an anatomy complete with large outputs nobody decided on: ask first. */
  const confirmLarge = (bits: number[]) => {
    const open = largeList.filter((l) => !l.kept && !l.removed && bits.includes(l.bit));
    if (!open.length) return true;
    return confirm(`${open.length} large output${open.length > 1 ? "s were" : " was"} not reviewed (` +
      open.map((l) => `${anatName(l.bit)} ${fmtMl(l.ml)}`).join(", ") + `). Mark complete anyway?\n\n` +
      "Keep the real ones (k) and remove the false positives first, so the label is all true positive.");
  };
  ($("all-complete") as HTMLInputElement).onchange = (e) => {
    const v = (e.target as HTMLInputElement).checked;
    if (v && !confirmLarge([0, 1, 2, 3])) { (e.target as HTMLInputElement).checked = false; return; }
    for (let b = 0; b < 4; b++) { complete[b] = v; st.dirty.add(b); }
    st.log("complete-all", { value: v }); markUnsaved(); renderAnat();
  };

  // ── space: all overlays off/on (see the CT itself while judging a node's extent) ──
  /** Fill + outline, or outline only (o); none while the overlays are hidden. */
  const applyOverlayStyle = () => {
    slice.setOverlayOpacity(overlaysHidden || outlineMode ? 0 : fillOpacity);
    slice.setOutlineOpacity(overlaysHidden ? 0 : 1);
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
    applyHeat();
    document.body.classList.toggle("overlays-hidden", overlaysHidden);
    st.log("overlays", { hidden: overlaysHidden });
    drawAll();
  };

  // ── data probe: what is at the voxel under the mouse ─────────────────────────
  const short = (a: string) => a === "abdominopelvic" ? "abd/pelvic" : a;
  let probeView: Orientation | null = null;
  const updateProbe = (o: Orientation, u: number, v: number) => {
    if (probeView && probeView !== o) $("p-" + probeView).style.display = "none";
    probeView = o;
    const el = $("p-" + o);
    const ijk = ijkAt(o, u, v);
    if (!st.inside(...ijk)) { el.style.display = "none"; return; }
    const i = st.index(...ijk), val = st.seg[i];
    const segs: string[] = [];
    for (const md of models) {
      if (!(val & (1 << md.bit))) continue;
      const lc = st.componentAt(md.bit, i);
      const flag = !lc ? "" : lc.kept ? ` <span style="color:#7ad992">✓ kept ${fmtMl(lc.ml)}</span>` : ` <span style="color:#ff8a5c">⚠ large ${fmtMl(lc.ml)}</span>`;
      segs.push(`<span class="lab" style="color:${hex(brighter(md.color))}">${short(md.anatomy)}</span> <span class="dim">(${val & NEW ? "added by you" : "model"})</span>${flag}`);
    }
    if (val & PREVIEW) segs.push(`<span class="lab">${edit ? short(anatName(edit.bit)) : ""} preview</span>`);
    if (val & REJ) {
      const lc = st.componentAt(4, i);
      segs.push(`<span class="lab" style="color:#ff8a90">removed false positive</span>${lc ? ` <span class="dim">${short(anatName(lc.bit))} ${fmtMl(lc.ml)} — restore in Large outputs</span>` : ""}`);
    }
    const probs = models.map((md, slot) => ({ md, code: st.sparse[slot].get(i) })).filter((x) => x.code > 0)
      .sort((a, b) => b.code - a.code)
      .map((x) => `${short(x.md.anatomy)} ${fmtP(pLo(x.code))}`);
    el.innerHTML = `<span class="dim">ijk</span> ${ijk.join(", ")}  <span class="dim">HU</span> ${Math.round(halfToFloat(ctHalf[i]))}\n` +
      `${segs.length ? segs.join(" + ") : '<span class="dim">not segmented</span>'}\n` +
      `<span class="dim">p</span> ${probs.length ? probs.join(" · ") : '<span class="dim">&lt; 1e-6 for every model</span>'}`;
    el.style.display = "block";
  };

  // ── view interaction ────────────────────────────────────────────────────────
  const sliceIx = new SliceInteractor({ ijkToRAS, rasLo, rasHi });
  const step = (o: Orientation, n: number) => {
    for (let k = 0; k < Math.abs(n); k++) off[o] = sliceIx.wheel(o, off[o], n > 0);
    snapPlane(o);
    drawAll();
  };
  let painting: Orientation | null = null;
  let lastDab: Vec3i | null = null;
  /** Undo position before the open stroke, and the last stroke that was a plain click (the first
   *  click of a double-click in paint mode: the double-click takes its dab back). */
  let strokeDepth0 = 0;
  let clickStroke: { t: number; before: number; after: number } | null = null;
  /** The 3D view should move to a painted-from-scratch node's first dab (done when the stroke ends). */
  let recentre3d = false;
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
    lockForBrush();
    const r = brushMm(), axis = NORMAL_AXIS[o];
    // fill the gap since the last dab so a fast stroke stays continuous
    const steps: Vec3i[] = [];
    if (lastDab && lastDab[axis] === ijk[axis]) {
      const d = [0, 1, 2].map((a) => (ijk[a] - lastDab![a]) * st.spacing[a]);
      const n = Math.ceil(Math.hypot(d[0], d[1], d[2]) / Math.max(0.5, r / 2));
      for (let k = 1; k < n; k++) steps.push([0, 1, 2].map((a) => Math.round(lastDab![a] + (ijk[a] - lastDab![a]) * k / n)) as Vec3i);
    }
    steps.push(ijk);
    const first = edit.kind === "paint" && !edit.changed;
    for (const p of steps) if (st.paintDisc(p, r, axis, edit.bit, brush === "erase")) edit.changed = true;
    // a node painted from scratch is centred where it is painted (its cross; its 3D view is rebuilt
    // there when the stroke ends, never mid-stroke)
    if (first && edit.changed) { edit.seed = ijk; edit.ras = ijkToRas(ijk); recentre3d = true; }
    lastDab = ijk;
    fill3d(); drawAll();
  };
  /** End the open paint/erase stroke (one undo step), wherever it is: the button came up, Esc,
   *  Done / Cancel, or a pointer-up the page never saw. */
  const endPaint = () => {
    if (!painting) return;
    const view = painting;
    st.endStroke();
    if (recentre3d && edit) { recentre3d = false; focus3d(edit.seed, anatColor(edit.bit)); }
    st.log(brush === "none" ? "stroke" : brush, { view, bit: edit?.bit, radius_mm: brushMm() });
    painting = null; lastDab = null;
    document.body.classList.remove("painting");
    markUnsaved(); refreshLarge(); renderEdit(); renderAnat(); drawAll();
  };
  /** The in-plane voxels a brush dab at `c` changes: exactly CaseState.paintDisc's rule. */
  const discOffsets = (axis: 0 | 1 | 2, r: number) => {
    const a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
    const r1 = Math.ceil(r / st.spacing[a1]), r2 = Math.ceil(r / st.spacing[a2]);
    const inside = (d1: number, d2: number) => Math.hypot(d1 * st.spacing[a1], d2 * st.spacing[a2]) <= r;
    return { a1, a2, r1, r2, inside };
  };
  const drawBrush = (o: Orientation, ctx: CanvasRenderingContext2D, W: number, H: number) => {
    if (!brushHover || brushHover.o !== o || brush === "none" || !edit) return;
    const axis = NORMAL_AXIS[o];
    const { a1, a2, r1, r2, inside } = discOffsets(axis, brushMm());
    const c = brushHover.ijk;
    const toScreen = (d1: number, d2: number) => {
      const p = [...c] as number[];
      p[a1] += d1; p[a2] += d2;
      const q = slice.rasToView(o, off[o], ijkToRas(p), W / H);
      return [q.u * W, q.v * H];
    };
    // outline of the voxel footprint: every voxel edge between an inside and an outside voxel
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
    ctx.setLineDash(brush === "erase" ? [3, 2] : []);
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
    if (on && (!edit || !field)) return;
    if (max3d === on) return;
    max3d = on;
    document.body.classList.toggle("max-3d", on);
    st.log("maximize", { view: "3d", on });
    drawAll();
  };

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
  const startRename = (n: number, cell: HTMLElement) => {
    const r = rulers.find((x) => x.n === n);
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
      if (keep && v !== r.name) { r.name = v; st.log("ruler-rename", { n, name: v }); rulersChanged(); }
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
  const deleteRuler = (n: number) => {
    const k = rulers.findIndex((x) => x.n === n);
    if (k < 0) return false;
    rulers.splice(k, 1);
    if (rulerSel === n) rulerSel = null;
    if (rulerHover?.n === n) rulerHover = null;
    st.log("ruler-delete", { n });
    toast(`ruler ${n} deleted`);
    rulersChanged();
    return true;
  };
  /** Go to a ruler: its own view on its slice, the other two through its middle. */
  const gotoRuler = (n: number) => {
    const r = rulers.find((x) => x.n === n);
    if (!r) return;
    rulerSel = n;
    const mid = [0, 1, 2].map((a) => (r.p1[a] + r.p2[a]) / 2) as Vec3;
    jumpTo(r.p1, [r.plane]);
    jumpTo(mid, ORIENTS.filter((o) => o !== r.plane));
    if (maxView && maxView !== r.plane) setMax(r.plane);
    if (!isWhole() && offscreen(r.plane, mid)) recenter(mid);
    st.log("ruler-goto", { n });
    renderRulers(); drawAll();
  };
  const setRulerMode = (on: boolean) => {
    if (on) { finishEdit(); removeMode = false; }
    rulerMode = on;
    st.log("ruler-mode", { on });
    renderEdit(); drawAll();
  };

  // ── Esc: step out of the innermost mode ───────────────────────────────────────
  //   a stroke in progress -> ends it (kept); paint/erase -> stops the brush (the node stays in
  //   edit; a node painted from scratch with nothing painted yet is dropped); ruler mode -> off;
  //   a node edit -> Cancel (reverts it); remove mode -> off; a maximized view -> restored.
  const escape = () => {
    if (painting) { endPaint(); return; }
    if (rulerDraw || rulerEdit) { rulerDraw = null; rulerEdit = null; drawAll(); return; }
    if (edit && brush !== "none") {
      if (edit.kind === "paint" && st.undoDepth() <= edit.undoDepth) cancelEdit();
      else setBrush("none");
      return;
    }
    if (rulerMode) { setRulerMode(false); return; }
    if (edit) { cancelEdit(); return; }
    if (removeMode) { setRemoveMode(false); return; }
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
    if (cs && performance.now() - cs.t < 700 && cs.after > cs.before && st.undoDepth() === cs.after) {
      st.undoLast(); residAll(); refreshLarge(); renderAnat();
    }
    setMax(maxView === o ? null : o);
  };

  for (const o of ORIENTS) {
    attachSliceControls(ov[o], {
      orient: o,
      getSlice: () => slice,
      step: (fwd) => { off[o] = sliceIx.wheel(o, off[o], fwd); snapPlane(o); },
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
            lockForBrush();
            strokeDepth0 = st.undoDepth();
            st.beginStroke(brush === "erase" ? "erase stroke" : "paint stroke");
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
            clickStroke = movedPx < 4 ? { t: performance.now(), before: strokeDepth0, after: st.undoDepth() } : null;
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
    let down: { x: number; y: number; t: number; alt: boolean } | null = null;
    ov[o].addEventListener("pointerdown", (e) => {
      if (e.button === 0 && !e.shiftKey && !e.metaKey && !e.ctrlKey) down = { x: e.clientX, y: e.clientY, t: performance.now(), alt: e.altKey };
    });
    ov[o].addEventListener("pointerup", (e) => {
      if (swallowUp) { swallowUp = false; down = null; return; }       // the second half of a double-click
      if (!down || e.button !== 0) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      const t0 = down.t, quick = performance.now() - t0 < 600;
      const alt = down.alt;
      down = null;
      if (moved > 4 || !quick || brush !== "none" || rulerConsumed || rulerMode) return;
      const r = ov[o].getBoundingClientRect();
      const ras = slice.viewToRas(o, off[o], (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, r.width / r.height);
      clearTimeout(clickTimer);
      clickTimer = setTimeout(() => { clickTimer = 0; handleClick(o, rasToIjk(ras), ras, alt); }, Math.max(0, 360 - (performance.now() - t0)));
    });
  }
  globalThis.addEventListener("resize", () => drawAll());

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
    // Esc always gets out: from a text box (the notes, the candidate sizes) it first leaves the
    // box; otherwise it steps out of the innermost mode (escape())
    if (e.key === "Escape") {
      e.preventDefault();
      if (typing) { el!.blur(); return; }
      if (el && el !== document.body) el.blur();
      escape();
      return;
    }
    if (typing) return;
    if (tag === "button" && e.key === " ") { e.preventDefault(); }
    const k = e.key;
    if ((e.metaKey || e.ctrlKey) && k.toLowerCase() === "z") { e.preventDefault(); undo(); return; }
    if ((e.metaKey || e.ctrlKey) && k.toLowerCase() === "s") { e.preventDefault(); save(false); return; }
    if (k === "ArrowUp" || k === "ArrowDown" || k === "PageUp" || k === "PageDown") {
      if (tag === "input") el!.blur();         // arrows always move slices, never a focused slider
      e.preventDefault();
      const n = (k === "PageUp" || k === "PageDown" ? 10 : 1) * (k === "ArrowUp" || k === "PageUp" ? 1 : -1);
      step(activeView, n);
      return;
    }
    const digit = /^Digit([1-4])$/.exec(e.code);
    if (digit) {
      e.preventDefault();
      const bit = +digit[1] - 1;
      if (e.shiftKey) clearAnat(bit); else setAnatomy(bit);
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
      case "Enter": finishEdit(); break;
      case "r": setRemoveMode(!removeMode); break;
      case "c": setRulerMode(!rulerMode); break;
      case "o": setOutlineMode(!outlineMode); break;
      case "Delete": case "Backspace": {
        // the ruler under the pointer, else the one last drawn / moved / picked
        const n = rulerHover?.n ?? rulerSel;
        if (n == null || !deleteRuler(n)) return;
        break;
      }
      case "k": keepNode(); break;
      case "b": setBrush(brush === "paint" ? "none" : "paint"); break;
      case "e": setBrush(brush === "erase" ? "none" : "erase"); break;
      case "u": undo(); break;
      case "n": gotoCandidate(candCur + 1); break;
      case "p": gotoCandidate(candCur - 1); break;
      case "z": toggleWhole(); break;
      case "s": save(false); break;
      case "m": ($("ly-model") as HTMLInputElement).click(); break;
      case "a": ($("ly-added") as HTMLInputElement).click(); break;
      case "x": ($("ly-rejected") as HTMLInputElement).click(); break;
      case "h": ($("ly-heat") as HTMLInputElement).click(); break;
      case "?": globalThis.open("help/cheatsheet.html", "lnq-cheatsheet"); break;
      default: return;
    }
    e.preventDefault();
  });
  ($("b-paint") as HTMLButtonElement).onclick = () => setBrush(brush === "paint" ? "none" : "paint");
  ($("b-erase") as HTMLButtonElement).onclick = () => setBrush(brush === "erase" ? "none" : "erase");
  ($("b-done") as HTMLButtonElement).onclick = () => finishEdit();
  ($("b-keep") as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); keepNode(); };
  ($("b-cancel") as HTMLButtonElement).onclick = () => cancelEdit();
  ($("b-remove") as HTMLButtonElement).onclick = () => {
    const e = edit;
    if (!e) return;
    const at = st.selection ? st.ijkOf(st.selection.voxels[0]) : e.seed;
    st.showPreview(null);
    setAdjusting(false);
    st.clearSelection(); edit = null; brush = "none"; renderEdit();
    const i = st.index(...at);
    if (st.bitAt(i) >= 0) removeAt(at); else drawAll();
  };
  const setRemoveMode = (on: boolean) => {
    if (on) { finishEdit(); rulerMode = false; }
    removeMode = on;
    st.log("remove-mode", { on });
    renderEdit(); drawAll();
  };
  ($("b-remove-mode") as HTMLButtonElement).onclick = () => setRemoveMode(!removeMode);
  for (const id of ["b-ruler", "b-ruler2"]) ($(id) as HTMLButtonElement).onclick = (ev) => { (ev.currentTarget as HTMLElement).blur(); setRulerMode(!rulerMode); };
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
  let saving = false;
  const save = async (next: boolean) => {
    if (saving) return;
    if (!canWrite) { toast(`view only: ${me.user} cannot save in ${cfg.db}`); return; }
    finishEdit();
    saving = true;
    const bits = [...st.dirty].sort();
    // only the rulers changed: they still need a save, so the current anatomy carries them
    if (rulersDirty && !bits.length) bits.push(activeBit);
    const rulersOut = rulers.map((r) => ({ n: r.n, name: r.name, p1: r.p1, p2: r.p2, length_mm: +rulerLen(r.p1, r.p2).toFixed(2),
      plane: r.plane, slice_ijk: rasToIjk(r.p1)[NORMAL_AXIS[r.plane]], created_at: r.created_at, created_by: r.created_by }));
    try {
      st.log("save", { bits, next });
      const large = st.largeComponents(fpMl);
      $("save-state").textContent = "saving…";
      const evBytes = new TextEncoder().encode(st.events.map((e) => JSON.stringify(e)).join("\n") + "\n");
      const evBlob = await putBlob(cfg, await sha256Hex(evBytes), evBytes, `${caseId}_events.jsonl`, "application/x-ndjson");
      const rej = await rejectedNrrd(st);
      const rejBlob = rej ? await putBlob(cfg, await sha256Hex(rej.bytes), rej.bytes, `${caseId}_rejected.seg.nrrd`, "application/octet-stream") : null;
      const saved: string[] = [];
      for (const bit of bits) {
        const md = models[st.slotOf(bit)];
        const proj = cfg.projects[md.anatomy];
        const seg = await segNrrd(st, bit);
        const segBlob = await putBlob(cfg, await sha256Hex(seg.bytes), seg.bytes, `${caseId}_${md.anatomy}.seg.nrrd`, "application/octet-stream");
        const nodes = st.nodes.filter((n) => n.bit === bit).map((n) => ({ ...n, p_lo: n.code != null ? pLo(n.code) : null }));
        const mk = new TextEncoder().encode(markupsJson(st, bit, nodes));
        const mkBlob = await putBlob(cfg, await sha256Hex(mk), mk, `${caseId}_${md.anatomy}.mrk.json`, "application/json");
        const head = await headAnnotation(proj.project_id, caseId);
        const v = ((head?.version as number) ?? 0) + 1;
        const id = `annotation:lnqweb.${proj.project_id.slice(8, 16)}.${caseId}.v${String(v).padStart(3, "0")}`;
        await putAnnotation({
          _id: id, type: "Annotation", name: `${caseId} ${md.anatomy} v${v}`, version: v,
          predecessor: head?._id ?? null, created_at: new Date().toISOString(), created_by: cfg.user,
          project_id: proj.project_id, case_id: caseId, study_uid: null,
          status: complete[bit] ? "approved" : "in_progress",
          producer: { kind: "manual", label: `lnq-annotate-web ${APP_VERSION}`, model_generation_id: null },
          notes: ($("notes") as HTMLTextAreaElement).value,
          // each ref names the attachment its blob really has (another case may have stored the same bytes first)
          seg_ref: { blob_id: segBlob.id, attachment: segBlob.attachment }, markups_ref: { blob_id: mkBlob.id, attachment: mkBlob.attachment },
          events_ref: { blob_id: evBlob.id, attachment: evBlob.attachment },
          rejected_ref: rejBlob ? { blob_id: rejBlob.id, attachment: rejBlob.attachment, voxels: rej!.voxels } : null,
          anatomy: md.anatomy, model: md.model, complete: complete[bit], cleared: st.cleared.has(bit) || st.muted[st.slotOf(bit)],
          voxels: seg.voxels, ml: +seg.ml.toFixed(3), extent_ijk: seg.extent,
          nodes, candidate_threshold: { code: candCode, p_lo: pLo(candCode) }, rulers: rulersOut,
          large_outputs: {
            flag_ml: fpMl,
            components: large.filter((l) => l.bit === bit).map((l) => ({ ml: +l.ml.toFixed(2), voxels: l.voxels, rep_ijk: l.rep,
              bbox_ijk: { lo: l.lo, hi: l.hi }, decision: l.removed ? "removed" : l.kept ? "kept" : "unreviewed" })),
            unreviewed: large.filter((l) => l.bit === bit && !l.kept && !l.removed).length,
          },
          quant: meta.quant.id, timing: { opened_at: openedAt, saved_at: new Date().toISOString(), active_s: activeSeconds() },
          app_version: APP_VERSION, payload: { version: "v1", worker_version: meta.worker_version, seg0_sha256: meta.seg0.sha256 },
          dev: cfg.dev,
        });
        saved.push(`${md.anatomy} v${v}`);
        st.dirty.delete(bit);
      }
      st.dirty.clear();
      st.rejDirty = false;
      if (saved.length) rulersDirty = false;
      unsaved = false;
      $("save-state").textContent = saved.length ? `saved ${saved.join(", ")} · ${new Date().toLocaleTimeString()}` : "nothing changed";
      ($("save-state") as HTMLElement).style.color = "#7ad992";
      toast(saved.length ? `saved to ${cfg.db}: ${saved.join(", ")}` : "nothing changed since the last save");
      if (next) {
        const k = cfg.cases.indexOf(caseId);
        location.href = `lnq-annotate.html?case=${cfg.cases[(k + 1) % cfg.cases.length]}`;
      }
    } catch (err) {
      $("save-state").textContent = "SAVE FAILED";
      ($("save-state") as HTMLElement).style.color = "#ff6b74";
      status(`save failed: ${(err as Error).message}`, true);
    } finally {
      saving = false;
    }
  };
  ($("save") as HTMLButtonElement).onclick = () => save(false);
  ($("save-next") as HTMLButtonElement).onclick = () => save(true);
  ($("undo") as HTMLButtonElement).onclick = () => undo();
  globalThis.addEventListener("beforeunload", (e) => { if (unsaved) e.preventDefault(); });

  // ── display controls ─────────────────────────────────────────────────────────
  const exampleColor = models[st.slotOf(1)]?.color ?? [200, 100, 230];
  ($("sw-model") as HTMLElement).style.background = hex(exampleColor);
  ($("sw-model") as HTMLElement).style.opacity = "0.75";
  ($("sw-added") as HTMLElement).style.background = hex(brighter(exampleColor));
  const layerBox = (id: string, apply: (on: boolean) => void) => {
    const el = $(id) as HTMLInputElement;
    el.onchange = () => { apply(el.checked); st.log("layer", { layer: id, on: el.checked }); el.blur(); drawAll(); };
  };
  layerBox("ly-heat", (on) => {
    heatOn = on;
    if (on && residStale) {
      // the first time: the whole scan's residual is computed now (a couple of seconds)
      status("computing the residual heat…");
      setTimeout(() => { applyHeat(); drawAll(); status(readyMsg()); }, 30);
      return;
    }
    applyHeat();
  });
  layerBox("ly-model", (on) => { labels.layers.model = on; labels.writePalette(); });
  layerBox("ly-added", (on) => { labels.layers.added = on; labels.writePalette(); });
  layerBox("ly-rejected", (on) => { labels.layers.rejected = on; labels.writePalette(); });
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
    slice.setWindowLevel(w, l); wlSel.blur(); drawAll();
  };

  mark("ui-setup");
  // ── go: the whole scan, the four segmentations only ─────────────────────────
  staleResid({ lo: [0, 0, 0], hi: st.dims.map((d) => d - 1) });   // the heat is computed when first shown
  candSlider.value = String(codeToSlider(candCode, TICKS, SLIDER_LO_P));
  showCandThr(); applyHeat(); applyOverlayStyle();
  fpSlider.value = String(fpToSlider(fpMl));
  renderEdit(); renderAnat(); renderRulers(); refreshCandidates();
  $("large-count").textContent = "checking…";
  const first = [...meta.auto_points].sort((a, b) => b.voxels - a.voxels)[0];
  if (first) { focusBox = { lo: first.bbox.lo, hi: first.bbox.hi }; jumpTo(ijkToRas(first.seed_ijk)); focus = ijkToRas(first.seed_ijk); }
  rememberVS(); updateZoomBtn();
  drawAll();
  const loadedMsg = `${st.dims.join("×")} · loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`;
  // prepare the NEXT case in the background so "Save & next" opens it from disk (one worker, low
  // priority, streamed to the cache; only this case and the next one are kept)
  const kk = cfg.cases.indexOf(caseId);
  const nextCase = kk >= 0 && cfg.cases.length > 1 ? cfg.cases[(kk + 1) % cfg.cases.length] : null;
  const prefetch: PrefetchState = { caseId: nextCase ?? "", done: !nextCase };
  const readyMsg = () => loadedMsg + (prefetch.done && nextCase && !prefetch.skipped && !prefetch.error ? " · next case ready" : "");
  (globalThis as unknown as { __lnqaPrefetch: PrefetchState }).__lnqaPrefetch = prefetch;
  pruneCache(nextCase ? [caseId, nextCase] : [caseId]);
  if (nextCase && !q.has("noprefetch")) {
    setTimeout(() => {
      prefetchCase(nextCase, cfg.payloadBase,
        async () => (await authFetch(`${cfg.payloadBase}/${nextCase}/meta.json`, { cache: "no-store" })).json(), prefetch)
        .then(() => {
          if (prefetch.error || prefetch.skipped) console.warn(`next case ${nextCase} not prepared: ${prefetch.error ?? prefetch.skipped}`);
          else console.info(`next case ${nextCase} prepared in ${prefetch.ms} ms (${prefetch.fromCache}/5 already cached)`);
          if ($("status").textContent === loadedMsg) status(readyMsg());
        });
    }, 1500);
  }
  status(loadedMsg);
  mark("first-frame");
  // large outputs need one pass over the whole scan (about a second): after the first frame, so
  // the views show first and the list (and the header's flag) fills in a moment later
  // (a timer, not requestAnimationFrame: rAF never fires in a hidden or fully covered window)
  await new Promise((r) => setTimeout(r, 50));
  refreshLarge(true);
  mark("large-outputs");
  console.info("LNQ Annotate load timing (ms)", loadTiming);
  st.log("load-timing", loadTiming);

  // test seam (web/test/annotate-smoke.ts)
  (globalThis as unknown as { __lnqa: unknown }).__lnqa = {
    st, cfg, caseId, save, undo, toggleWhole, me, canWrite, authStats,
    unsaved: () => unsaved,
    clickIjk: (ijk: Vec3i, alt = false) => handleClick(null, ijk, ijkToRas(ijk), alt),
    candidates: () => candList, gotoCandidate,
    setCandThreshold: (p: number) => { candSlider.value = String(codeToSlider(codeOf(p), TICKS, SLIDER_LO_P)); candSlider.dispatchEvent(new Event("input")); },
    setExtent: (p: number) => { extSlider.value = String(codeToSlider(codeOf(p), TICKS, SLIDER_LO_P)); applyExtent(); },
    edit: () => edit && { kind: edit.kind, bit: edit.bit, code: edit.code, locked: edit.locked, voxels: nodeVoxels() },
    done: finishEdit, cancel: cancelEdit, setRemoveMode, removeMode: () => removeMode, overlaysHidden: () => overlaysHidden,
    large: () => largeList, gotoLarge, keepNode, keepLarge, removeLarge, restoreLarge, nodeKept, flagsText: () => $("flags").textContent,
    setFpMl: (v: number) => { fpSlider.value = String(fpToSlider(v)); fpSlider.dispatchEvent(new Event("input")); fpSlider.dispatchEvent(new Event("change")); },
    fpMl: () => fpMl, adjusting: () => labels.adjusting, extNote: () => $("ext-note").textContent,
    probeText: (o: Orientation = "axial") => $("p-" + o).textContent, step: (n: number) => step("axial", n), sliceIndex: () => sliceIndex("axial"),
    getDoc, ready: true, loadTiming,
    /** Page (CSS px) position of a voxel in a view: the user-guide screenshots point arrows at it. */
    screenOf: (o: Orientation, ijk: Vec3i) => {
      const r = ov[o].getBoundingClientRect();
      const q = slice.rasToView(o, off[o], ijkToRas(ijk), r.width / r.height);
      return [r.left + q.u * r.width, r.top + q.v * r.height];
    },
    sliceTo: (ijk: Vec3i) => { jumpTo(ijkToRas(ijk)); drawAll(); },
    toggleOverlays, setBrush: (b: "none" | "paint" | "erase") => setBrush(b), brush: () => brush, painting: () => painting,
    rulers: () => rulers.map((r) => ({ ...r, mm: +rulerLen(r.p1, r.p2).toFixed(2) })), rulerMode: () => rulerMode, setRulerMode,
    rulerSel: () => rulerSel, rulersDirty: () => rulersDirty, gotoRuler, deleteRuler,
    maxView: () => maxView, max3d: () => max3d, setMax, setMax3d, outlineMode: () => outlineMode, setOutlineMode,
    /** Marching-ants loops on a view's slice (0 when there is no preview there). */
    antsLoops: (o: Orientation = "axial") => antsOf(o)?.loops.length ?? 0,
    jumpMark: () => jumpMark && { ijk: rasToIjk(jumpMark.ras), live: performance.now() < jumpMark.until },
    /** The 3D view's pick at (u, v) in [0, 1] (RAS, or null for no surface there). */
    pick3d: async (u: number, v: number) => { draw3d(); return await scene.pick(u, v); },
    offsets: () => ({ ...off }), sliceIndexOf: (o: Orientation) => sliceIndex(o),
    /** Page (CSS px) position of an RAS point in a view. */
    screenOfRas: (o: Orientation, ras: Vec3) => {
      const r = ov[o].getBoundingClientRect();
      const q = slice.rasToView(o, off[o], ras, r.width / r.height);
      return [r.left + q.u * r.width, r.top + q.v * r.height];
    },
  };
}

main().catch((e) => { console.error(e); status(String(e), true); });
