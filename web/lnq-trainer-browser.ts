/**
 * LNQ Trainer, replay: watch a training session as it happened.
 *
 * A session's action log (LNQTrainer/server/lnq_trainer_server/oplog.py) holds every action a
 * reader took and the picture she had after it, in SlicerLive's session-store layout: one mrson
 * command op per line, bulk in content-addressed blobs. This page plays that log back against the
 * CT. Nothing is recomputed and no model is needed: what is drawn is what was logged.
 *
 *   lnq-trainer.html?replay=trainer/<bundle>/[&seq=<n>]
 *
 * The bundle is what `lnq_trainer_server export-replay` writes: session.json, log/*.ops.jsonl,
 * blobs/, ct/<case>.nrrd. Flat voxel indices are (z * ny + y) * nx + x, the NRRD's own order.
 *
 * Label byte, one per voxel:  bits 0-2 probability band (0 = below the lowest logged level)
 *   0x08 truth (robot sessions)   0x10 kept as a node   0x20 removed   0x40 this action's voxels
 *
 * Rendering and slice interaction are SlicerLive's, set up the way LNQ Annotate does.
 */
import { initDevice } from "@slicerlive/render/device.ts";
import { SliceRenderer, type Orientation } from "@slicerlive/render/slice-renderer.ts";
import { SliceInteractor } from "@slicerlive/render/slice-interactor.ts";
import { attachSliceControls } from "@slicerlive/render/demos/slice-control.ts";
import { patientToTextureFromIjkToRAS, volumeAABBFromIjkToRAS, type Vec3 } from "@slicerlive/render/mat4.ts";
import { CT_PRESETS } from "./lnq-review-scene.ts";
import { fetchTypedNrrd } from "./annotate/nrrd-typed.ts";
import { createCtTexture } from "./annotate/gpu-volumes.ts";
import { codeOf, codeToSlider, fmtP, pLo, sliderToCode } from "./annotate/quant.ts";

const ORIENTS: Orientation[] = ["axial", "coronal", "sagittal"];
const BAND = 0x07, TRUTH = 0x08, KEPT = 0x10, REMOVED = 0x20, NOW = 0x40;
const DEFAULT_LEVELS = [1e-2, 0.1, 0.3, 0.5, 0.8].map(codeOf);
const $ = (id: string) => document.getElementById(id)!;
const box = (id: string) => $(id) as HTMLInputElement;
const status = (m: string, err = false) => { const e = $("status"); e.textContent = m; e.style.color = err ? "#ff6b74" : "#9fb3d0"; };

interface Ref { hash: string; dtype: string; count: number; delta?: boolean }
interface Picture { full: boolean; voxels: number; idx: Ref; val: Ref; levels?: number[] }
interface Question { id: string; kind: string; level: number; seed: number[]; voxels: number; ml: number; p: number; score: number; entropy?: number; bbox?: { lo: number[]; hi: number[] } }
// deno-lint-ignore no-explicit-any
type Data = Record<string, any>;
interface Entry { seq: number; t: number; wall: number; origin: string; role: string; op: { id: string; cmd: string; args: Data }; data: Data }
interface Visit { open: number; end: number; case_id: string; kept: number; removed: number; skipped: number; answers: number }
interface CaseInfo { ct: string; shape: number[]; spacing: number[]; truth?: Ref }
type Arr = Uint32Array | Uint16Array | Uint8Array;

async function main() {
  const q = new URLSearchParams(location.search);
  const live = q.has("server");
  let base = live ? (q.get("server") || "trainer-api/") : (q.get("replay") ?? "");
  if (!base) { status("add ?replay=trainer/<bundle>/ or ?server to the address", true); $("banner").textContent = "No session. Add ?replay=trainer/<bundle>/ (a recorded session) or ?server (a running one) to the address."; return; }
  if (!base.endsWith("/")) base += "/";
  document.body.classList.toggle("live", live);
  $("mode").textContent = live ? "LIVE" : "REPLAY";
  const getJson = async (path: string) => {
    const r = await fetch(base + path);
    if (!r.ok) throw new Error(`${path}: ${r.status} ${(await r.text()).slice(0, 200)}`);
    return r.json();
  };
  const postJson = async (path: string, body: Data) => {
    const r = await fetch(base + path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error(`${path}: ${r.status} ${(await r.text()).slice(0, 200)}`);
    return r.json();
  };
  if (!("gpu" in navigator)) { status("WebGPU not available: needs Chrome/Edge 113+ or Safari 18+", true); return; }

  // ── the log ────────────────────────────────────────────────────────────────
  status("reading the action log…");
  const meta = await getJson(live ? "oplog/session.json" : "session.json");
  const entries: Entry[] = [];
  if (live) entries.push(...await getJson("oplog/entries?after=0&limit=1000000"));
  else {
    for (const name of meta.logs as string[]) {
      const text = await (await fetch(base + name)).text();
      for (const line of text.split("\n")) if (line.trim()) entries.push(JSON.parse(line));
    }
    if (!entries.length) { status("the log is empty", true); return; }
  }
  const cases = (meta.cases ?? {}) as Record<string, CaseInfo>;
  const virtual = meta.clock === "virtual";
  const t0 = () => virtual ? 0 : (entries[0]?.t ?? Date.now());
  const cmdOf = (e: Entry) => e.op.cmd;

  const visits: Visit[] = [];
  let evals: { min: number; dice: number; raw?: number; d: Data }[] = [];
  let tMax = 1;
  /** Rebuild what is derived from the entries (a live session's log grows). */
  function reindex() {
    visits.length = 0;
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i];
      if (live && cmdOf(e) === "open") cases[e.op.id] ??= { ct: "", shape: e.data.shape, spacing: e.data.spacing };
      if (cmdOf(e) === "open" && cases[e.op.id]) {
        if (visits.length) visits[visits.length - 1].end = i - 1;
        visits.push({ open: i, end: entries.length - 1, case_id: e.op.id, kept: 0, removed: 0, skipped: 0, answers: 0 });
      } else if (visits.length) {
        const v = visits[visits.length - 1];
        if (e.op.id !== v.case_id) continue;
        if (cmdOf(e) === "answer" && !e.data.error) {
          v.answers++;
          if (e.op.args.verb === "remove") v.removed++; else if (e.op.args.verb === "confirm" || e.op.args.verb === "add") v.kept++;
        } else if (cmdOf(e) === "note" && e.op.args.kind === "skip") v.skipped++;
      }
    }
    evals = entries.filter((e) => cmdOf(e) === "metric" && e.data.kind === "eval")
      .map((e) => ({ min: e.data.minutes as number, dice: e.data.dice as number, raw: e.data.raw_dice as number | undefined, d: e.data }));
    tMax = Math.max(1, entries.length ? (entries[entries.length - 1].t - t0()) / 60000 : 1, ...evals.map((x) => x.min));
    if ($("scrub")) box("scrub").max = String(Math.max(0, entries.length - 1));
  }
  reindex();
  const visitOf = (i: number) => { let k = -1; for (let v = 0; v < visits.length && visits[v].open <= i; v++) k = v; return k; };
  /** The question an answer was about: looked up in the list she had before answering. */
  const questionOf = (i: number): Question | null => {
    const id = entries[i].op.args.question;
    if (!id) return null;
    for (let j = i - 1; j >= 0; j--) {
      const d = entries[j].data;
      if (entries[j].op.id === entries[i].op.id && d.questions) return (d.questions as Question[]).find((x) => x.id === id) ?? null;
      if (cmdOf(entries[j]) === "open") break;
    }
    return null;
  };
  const clock = (ms: number) => {
    const s = Math.max(0, Math.round((ms - t0()) / 1000));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };
  $("who").textContent = `${meta.name || meta.id} · ${virtual ? "robot reader, simulated time" : live ? "live" : "wall-clock time"}`;
  $("truth-row").style.display = Object.values(cases).some((c) => c.truth) ? "" : "none";

  // ── bulk ───────────────────────────────────────────────────────────────────
  const blobs = new Map<string, Promise<Arr>>();
  const blobSize = new Map<string, number>();
  let blobBytes = 0;
  const blob = (ref: Ref): Promise<Arr> => {
    const key = ref.hash + (ref.delta ? "+" : "");
    let p = blobs.get(key);
    if (!p) {
      p = (async () => {
        const res = await fetch(base + (live ? "oplog/blobs/" : "blobs/") + ref.hash);
        if (!res.ok) throw new Error(`blob ${ref.hash.slice(0, 15)}…: ${res.status}`);
        const buf = await new Response(res.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
        const a: Arr = ref.dtype === "<u4" ? new Uint32Array(buf) : ref.dtype === "<u2" ? new Uint16Array(buf) : new Uint8Array(buf);
        if (ref.delta) { let s = 0; for (let i = 0; i < a.length; i++) { s += a[i]; a[i] = s; } }
        return a;
      })();
      blobs.set(key, p);
      // keep about 300 MB of decoded blobs: a real CT's picture changes are megabytes each
      blobBytes += ref.count * (ref.dtype === "<u4" ? 4 : ref.dtype === "<u2" ? 2 : 1);
      blobSize.set(key, ref.count * (ref.dtype === "<u4" ? 4 : ref.dtype === "<u2" ? 2 : 1));
      while (blobBytes > (300 << 20) && blobs.size > 8) {
        const oldest = blobs.keys().next().value!;
        blobBytes -= blobSize.get(oldest) ?? 0;
        blobs.delete(oldest); blobSize.delete(oldest);
      }
    }
    return p;
  };

  // ── GPU ────────────────────────────────────────────────────────────────────
  const gpu = await initDevice();
  const dev = gpu.device;
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const srgb = (preferred + "-srgb") as GPUTextureFormat;
  const slice = new SliceRenderer(gpu, srgb);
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
  const palette = dev.createTexture({ size: [256, 2], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });

  // ── the case on screen ─────────────────────────────────────────────────────
  let caseId = "";
  let dims = [1, 1, 1], sliceVox = 1, nVox = 1;
  let seg = new Uint8Array(1);
  let ijkToRAS: number[] = [];
  let ctTex: GPUTexture | null = null, labelTex: GPUTexture | null = null;
  let sliceIx: SliceInteractor | null = null;
  let displayBand = 4, nBands = 5, levels = DEFAULT_LEVELS;
  let dirty: [number, number] | null = null;                 // z range of seg to upload
  const touch = (z0: number, z1: number) => { dirty = dirty ? [Math.min(dirty[0], z0), Math.max(dirty[1], z1)] : [z0, z1]; };
  const off: Record<Orientation, number> = { axial: 0.5, coronal: 0.5, sagittal: 0.5 };
  const ijkToRas = (p: number[]): Vec3 => { const m = ijkToRAS; return [0, 1, 2].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]) as Vec3; };
  const rasToIjk = (r: Vec3): number[] => {
    const m = ijkToRAS;
    const A = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
    const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    const inv = [
      [(A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det, (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det, (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det],
      [(A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det, (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det, (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det],
      [(A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det, (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det, (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det],
    ];
    const d = [r[0] - m[3], r[1] - m[7], r[2] - m[11]];
    return [0, 1, 2].map((a) => Math.round(inv[a][0] * d[0] + inv[a][1] * d[1] + inv[a][2] * d[2]));
  };
  const ijkAtUV = (o: Orientation, u: number, v: number) =>
    rasToIjk(slice.viewToRas(o, off[o], u, v, Math.max(1, cv[o].clientWidth) / Math.max(1, cv[o].clientHeight)))
      .map((x, a) => Math.max(0, Math.min(dims[a] - 1, x)));
  const jumpTo = (ras: Vec3) => { for (const o of ORIENTS) off[o] = slice.offset01Along(o, ras); };
  const wholeView = () => slice.setViewState({ axial: { panU: 0, panV: 0, zoom: 1 }, coronal: { panU: 0, panV: 0, zoom: 1 }, sagittal: { panU: 0, panV: 0, zoom: 1 } });

  async function loadCase(id: string) {
    if (id === caseId) return;
    status(`loading ${id}…`);
    const ct = await fetchTypedNrrd(live ? `${base}cases/${id}/ct.nrrd` : base + cases[id].ct);
    if (!(ct.data instanceof Int16Array)) throw new Error(`${id}: the CT must be int16`);
    ctTex?.destroy(); labelTex?.destroy();
    dims = ct.dims; sliceVox = dims[0] * dims[1]; nVox = sliceVox * dims[2];
    ijkToRAS = ct.ijkToRAS;
    seg = new Uint8Array(nVox);
    ctTex = createCtTexture(dev, ct.data, dims as [number, number, number]).tex;
    labelTex = dev.createTexture({ size: dims, dimension: "3d", format: "r8uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const p2t = patientToTextureFromIjkToRAS(ijkToRAS, dims as Vec3);
    const [rasLo, rasHi] = volumeAABBFromIjkToRAS(ijkToRAS, dims as Vec3);
    slice.setVolume(p2t, rasLo, rasHi);
    slice.setTextures(ctTex);
    slice.setLabelOverlay(labelTex, palette, 1);
    slice.setOverlayOpacity(0.4);
    slice.setOutlineOpacity(1.0);
    slice.setOutlineWidth(2);
    applyWL();
    sliceIx = new SliceInteractor({ ijkToRAS, rasLo, rasHi });
    wholeView();
    caseId = id;
    kept = removed = now = truth = null;
  }

  function upload() {
    if (!dirty || !labelTex) return;
    const [z0, z1] = dirty; dirty = null;
    const step = Math.max(1, Math.floor((32 << 20) / sliceVox));
    for (let k = z0; k <= z1; k += step) {
      const k1 = Math.min(z1 + 1, k + step);
      dev.queue.writeTexture({ texture: labelTex, origin: [0, 0, k] }, seg.subarray(k * sliceVox, k1 * sliceVox),
        { bytesPerRow: dims[0], rowsPerImage: dims[1] }, [dims[0], dims[1], k1 - k]);
    }
  }

  let kept: Arr | null = null, removed: Arr | null = null, now: Arr | null = null, truth: Arr | null = null;
  const mark = (idx: Arr | null, bit: number, on: boolean) => {
    if (!idx || !idx.length) return;
    if (on) for (let i = 0; i < idx.length; i++) seg[idx[i]] |= bit;
    else for (let i = 0; i < idx.length; i++) seg[idx[i]] &= ~bit;
    touch(Math.floor(idx[0] / sliceVox), Math.floor(idx[idx.length - 1] / sliceVox));
  };
  async function applyPicture(pic: Picture) {
    const [idx, val] = await Promise.all([blob(pic.idx), blob(pic.val)]);
    const lv = pic.levels ?? DEFAULT_LEVELS;
    if (pic.full) { for (let i = 0; i < nVox; i++) seg[i] &= ~BAND; touch(0, dims[2] - 1); levels = lv; nBands = lv.length; }
    if (!idx.length) return;
    if (pic.levels) for (let k = 0; k < idx.length; k++) seg[idx[k]] = (seg[idx[k]] & ~BAND) | (val[k] & BAND);
    else {
      for (let k = 0; k < idx.length; k++) {
        let b = 0; while (b < lv.length && val[k] >= lv[b]) b++;
        seg[idx[k]] = (seg[idx[k]] & ~BAND) | b;
      }
    }
    touch(Math.floor(idx[0] / sliceVox), Math.floor(idx[idx.length - 1] / sliceVox));
  }
  async function applyPinned(d: Data) {
    if (d.positive) { const a = await blob(d.positive); mark(kept, KEPT, false); kept = a; mark(kept, KEPT, true); }
    if (d.removed) { const a = await blob(d.removed); mark(removed, REMOVED, false); removed = a; mark(removed, REMOVED, true); }
  }

  // ── what is drawn ──────────────────────────────────────────────────────────
  let candOverride: boolean | null = null;       // the viewer's own choice, when made
  let candLogged = true;                         // what the session had at this point
  const candOn = () => candOverride ?? candLogged;
  function writePalette() {
    const pal = new Uint8Array(256 * 2 * 4);
    const showCand = candOn(), showHeat = box("show-heat").checked, showKept = box("show-kept").checked;
    const showRemoved = box("show-removed").checked, showTruth = box("show-truth").checked;
    const ice: number[][] = [[0, 85, 130], [0, 130, 190], [0, 170, 230], [110, 225, 255], [200, 245, 255], [255, 255, 255], [255, 255, 255]];
    for (let v = 1; v < 256; v++) {
      const band = v & BAND;
      let c: number[] | null = null;
      if (v & NOW) c = [255, 255, 255, 255];
      else if ((v & KEPT) && showKept) c = [255, 240, 176, 255];
      else if ((v & REMOVED) && showRemoved) c = [255, 60, 70, 120];
      else if (band >= displayBand && showCand) c = (v & TRUTH) && showTruth ? [190, 225, 70, 210] : [255, 176, 0, 185];
      else if (band > 0 && showHeat) c = [...ice[Math.min(band, ice.length) - 1], 70 + 25 * band];
      else if ((v & TRUTH) && showTruth) c = [57, 217, 138, 160];
      if (!c) continue;
      pal.set(c, (256 + v) * 4);
    }
    dev.queue.writeTexture({ texture: palette }, pal, { bytesPerRow: 256 * 4 }, [256, 2]);
  }
  const applyWL = () => { const [w, l] = CT_PRESETS[(($("wl-preset") as HTMLSelectElement).value)] ?? [350, 40]; slice.setWindowLevel(w, l); };

  let ring: { ras: Vec3; color: string } | null = null;
  const drawOverlay = (o: Orientation) => {
    const c = ov[o]; fit(c);
    const ctx = c.getContext("2d")!;
    ctx.clearRect(0, 0, c.width, c.height);
    if (drag && drag.o === o) {
      const a = slice.rasToView(o, off[o], ijkToRas(drag.a), c.width / c.height);
      const b = slice.rasToView(o, off[o], ijkToRas(drag.b), c.width / c.height);
      ctx.lineWidth = 2; ctx.strokeStyle = "#ffffff"; ctx.setLineDash([6, 4]);
      ctx.strokeRect(Math.min(a.u, b.u) * c.width, Math.min(a.v, b.v) * c.height, Math.abs(a.u - b.u) * c.width, Math.abs(a.v - b.v) * c.height);
      ctx.setLineDash([]);
    }
    if (!ring) return;
    const p = slice.rasToView(o, off[o], ring.ras, c.width / c.height);
    if (Math.abs(p.distMm) > 3) return;
    const x = p.u * c.width, y = p.v * c.height, r = Math.max(18, c.width * 0.035);
    ctx.lineWidth = 2; ctx.strokeStyle = ring.color;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath();
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { ctx.moveTo(x + dx * r, y + dy * r); ctx.lineTo(x + dx * (r + 10), y + dy * (r + 10)); }
    ctx.stroke();
  };
  let rafPending = 0;
  const drawNow = () => {
    if (!ctTex) return;
    upload();
    for (const o of ORIENTS) {
      fit(cv[o]);
      slice.setPlane(o, off[o]);
      slice.renderToView(cx[o].getCurrentTexture().createView({ format: srgb }), cv[o].width, cv[o].height);
      drawOverlay(o);
    }
  };
  // a timer as well as rAF: rAF never fires in a hidden or covered window
  const drawAll = () => {
    if (rafPending) return;
    const run = () => { if (!rafPending) return; cancelAnimationFrame(rafPending); rafPending = 0; drawNow(); };
    rafPending = requestAnimationFrame(run);
    setTimeout(run, 60);
  };
  for (const o of ORIENTS) {
    attachSliceControls(ov[o], {
      orient: o,
      getSlice: () => slice,
      step: (fwd) => { if (sliceIx) off[o] = sliceIx.wheel(o, off[o], fwd); },
      redraw: drawAll,
      // the outline tool (live): a drag is a box on this slice, a click is a point
      hooks: {
        onLeftGrab: (u, v) => {
          if (!live || !outlining || busy || !liveCase()) return false;
          const p = ijkAtUV(o, u, v);
          drag = { o, a: p, b: p };
          return true;
        },
        onLeftDrag: (u, v) => { if (drag) { drag.b = ijkAtUV(o, u, v); drawAll(); } },
        onLeftDrop: () => { if (drag) finishDrag(); },
      },
    });
  }
  globalThis.addEventListener("resize", drawAll);

  // ── moving through the log ─────────────────────────────────────────────────
  let cur = -1, openAt = -1, applied = -1;
  async function show(i: number) {
    if (!entries.length) { renderLive(); return; }
    i = Math.max(0, Math.min(entries.length - 1, i));
    const e = entries[i];
    const vi = visitOf(i);
    if (vi >= 0) {
      const v = visits[vi], open = entries[v.open];
      if (v.open !== openAt || i < applied) {
        await loadCase(v.case_id);
        seg.fill(0); touch(0, dims[2] - 1);
        kept = removed = now = null;
        const tr = cases[v.case_id].truth;
        truth = tr ? await blob(tr) : null;
        mark(truth, TRUTH, true);
        await applyPicture(open.data.picture);
        const dcode = open.data.levels?.display ?? codeOf(0.5);
        displayBand = levels.filter((l) => l <= dcode).length || 1;
        await applyPinned(open.data);
        openAt = v.open; applied = v.open;
      }
      for (let j = applied + 1; j <= i; j++) {
        const x = entries[j];
        if (x.op.id !== v.case_id || x.data.error) continue;
        if ((cmdOf(x) === "answer" || cmdOf(x) === "undo") && x.data.picture) { await applyPicture(x.data.picture); await applyPinned(x.data); }
      }
      applied = Math.max(applied, i);
      // what the session had switched on at this point
      candLogged = !!open.data.show_candidates;
      for (let j = v.open + 1; j <= i; j++) {
        const x = entries[j];
        if (cmdOf(x) === "note" && x.op.args.kind === "display" && "candidates" in x.op.args) candLogged = !!x.op.args.candidates;
      }
      mark(now, NOW, false); now = null;
      ring = null;
      pick = null;
      if (cmdOf(e) === "answer" && e.op.id === v.case_id && !e.data.error) {
        if (e.data.voxels) { now = await blob(e.data.voxels); mark(now, NOW, true); }
        const s = e.op.args.seed as number[] | undefined;
        if (s) focusOn(s, e.op.args.verb === "remove" ? "#ff5a64" : "#7ad992");
      } else if (cmdOf(e) === "note" && e.op.args.kind === "skip") {
        const at = (e.op.args.seed as number[] | undefined) ?? questionOf(i)?.seed;
        if (at) focusOn(at, "#9fb3d0");
      } else if (cmdOf(e) === "open") {
        wholeView();
        const first = (e.data.questions as Question[] | undefined)?.[0];
        if (first) jumpTo(ijkToRas(first.seed));
      }
    }
    cur = i;
    writePalette();
    renderPanel();
    renderLive();
    drawAll();
    status(`${entries.length} actions · ${visits.length} case visits`);
  }
  function focusOn(seed: number[], color: string) {
    const ras = ijkToRas(seed);
    jumpTo(ras);
    ring = { ras, color };
    if (box("follow").checked) {
      const w = Math.max(1, cv.axial.clientWidth), h = Math.max(1, cv.axial.clientHeight);
      slice.setMirrorFrame("axial", ras, 170, 170 * h / w);
    }
  }
  let chain: Promise<void> = Promise.resolve();
  const seek = (i: number) => {
    chain = chain.then(() => show(i)).catch((err) => { console.error(err); status(String(err.message ?? err), true); });
    return chain;
  };

  // ── playback ───────────────────────────────────────────────────────────────
  let playing = false, timer = 0;
  const setPlaying = (on: boolean) => {
    playing = on; clearTimeout(timer);
    $("b-play").textContent = on ? "⏸ pause" : "▶ play";
    $("b-play").classList.toggle("on", on);
    if (on) tick();
  };
  const tick = () => {
    if (!playing) return;
    if (cur >= entries.length - 1) { setPlaying(false); return; }
    const speed = Number(($("speed") as HTMLSelectElement).value);
    // Reader time between two actions, at the chosen speed; a long pause (a case being read,
    // a night of training) is squeezed, as in SlicerLive's recording player.
    const gap = entries[cur + 1].t - entries[cur].t;
    const quiet = ["metric", "next", "preload"].includes(cmdOf(entries[cur + 1]));
    const wait = speed <= 0 ? 30 : quiet ? 120 : Math.min(1800, Math.max(350, gap / speed));
    timer = setTimeout(() => { seek(cur + 1).then(tick); }, wait);
  };

  // ── the panel ──────────────────────────────────────────────────────────────
  const pct = (x: number) => `${Math.round(100 * x)}%`;
  const ml = (x: number) => x >= 10 ? `${x.toFixed(0)} mL` : x >= 1 ? `${x.toFixed(1)} mL` : `${x.toFixed(2)} mL`;
  const model = (v: Data | undefined) => v ? `network v${v.backbone}, ${v.head} live fit${v.head === 1 ? "" : "s"}` : "";
  function describe(i: number): { what: string; why: string; cls: string } {
    const e = entries[i], a = e.op.args, d = e.data, who = e.role === "agent" ? "The robot" : e.role === "human" ? e.origin : "The server";
    const c = cmdOf(e);
    if (c === "open") {
      const n = d.questions_total ?? (d.questions?.length ?? 0);
      const hidden = d.show_candidates ? "" : " Candidates start hidden at this point: fewer than five cases have been worked on.";
      return { what: `${who} opened ${e.op.id}`, why: `${model(d.versions)}. ${n} candidate${n === 1 ? "" : "s"} to judge here.${hidden}`, cls: "" };
    }
    if (c === "answer") {
      if (d.error) return { what: `${who}: answer not taken`, why: String(d.error), cls: "skip" };
      const qq = questionOf(i);
      const about = qq ? `${ml(qq.ml)}; the model gave it p = ${fmtP(qq.p)}${qq.kind === "whisper" ? ", too faint to draw as a candidate" : ""}.` : "";
      const after = `The picture changed in ${Number(d.picture?.voxels ?? 0).toLocaleString()} voxels; ${d.questions_total ?? d.questions?.length ?? 0} candidates left. ${model(d.versions)}.`;
      if (a.verb === "remove") return { what: `${who} removed a candidate: not a node`, why: `${about} ${after}`, cls: "remove" };
      if (a.verb === "confirm") {
        const was = qq?.level, lvl = a.level as number;
        const tuned = was !== undefined && was !== lvl;
        const what = a.note?.more ? `${who} kept more of a node already kept`
          : tuned
          ? `${who} kept a node and ${lvl < was! ? "widened" : "tightened"} its extent: p ≥ ${fmtP(pLo(lvl))} (shown at ${fmtP(pLo(was!))})`
          : `${who} kept a node as shown`;
        const fitTxt = a.note?.fit !== undefined ? ` Overlap with the truth at that extent: ${pct(a.note.fit)}.` : "";
        return { what, why: `${about}${fitTxt} ${after}`, cls: "confirm" };
      }
      if (a.verb === "paint" && a.note?.tool) {
        const fitTxt = a.note.fit !== undefined ? ` Overlap with the truth: ${pct(a.note.fit)}.` : "";
        return { what: `${who} outlined a node with ${a.note.tool}`, why: `${a.note.prompts ?? "?"} prompt${a.note.prompts === 1 ? "" : "s"}${a.note.first ? ` (first a ${a.note.first})` : ""}; kept as it came out.${fitTxt} ${after}`, cls: "confirm" };
      }
      if (a.verb === "paint") return { what: `${who} painted ${a.value ? "a node" : "not a node"}`, why: after, cls: a.value ? "confirm" : "remove" };
      if (a.verb === "add") return { what: `${who} added a node the model had missed`, why: after, cls: "confirm" };
      return { what: `${who}: ${a.verb}`, why: after, cls: "" };
    }
    if (c === "undo") return { what: `${who} took back an answer`, why: model(d.versions), cls: "skip" };
    if (c === "note") {
      if (a.kind === "skip") {
        const fit = a.fit !== undefined ? ` (best overlap ${pct(a.fit)})` : "";
        const why = a.why === "already kept" ? "It lies on a node already kept, and tightening it shows nothing new."
          : a.why === "no extent fits" || a.fit !== undefined ? `A true node, but no extent of this candidate fits it${fit}. Nothing was painted.`
          : "No answer given.";
        return { what: `${who} looked and moved on`, why: `${why}${a.seed ? " It will not be asked again until the model changes." : ""}`, cls: "skip" };
      }
      if (a.kind === "session") return { what: `A sitting starts`, why: a.robot ? `Robot reader, "${a.robot.mode}" mode, ${a.minutes} minutes.` : "", cls: "" };
      if (a.kind === "display") return { what: `${who} switched the candidates ${a.candidates ? "on" : "off"}`, why: "", cls: "" };
      return { what: `${who}: ${a.kind}`, why: "", cls: "" };
    }
    if (c === "close") {
      return d.complete && a.complete
        ? { what: `${who} marked ${e.op.id} complete`, why: "Every node in the scan is marked, so everything else counts as background.", cls: "confirm" }
        : { what: `${who} left ${e.op.id}`, why: `${d.labels?.positive?.toLocaleString() ?? 0} voxels kept, ${d.labels?.negative?.toLocaleString() ?? 0} marked not a node.`, cls: "" };
    }
    if (c === "model") return { what: `New network weights took over: v${d.versions?.backbone}`, why: `Trained on the answers from ${d.annotated} case${d.annotated === 1 ? "" : "s"}. The live fit starts again from the new network.`, cls: "model" };
    if (c === "next") return { what: e.op.id === "session" ? "No case left to choose" : `Next case: ${e.op.id}`, why: `Chosen by ${a.order === "uncertainty" ? "expected gain per minute" : a.order}.`, cls: "" };
    if (c === "preload") return { what: `${e.op.id} prepared in the background`, why: "", cls: "" };
    if (c === "metric") {
      if (d.kind === "eval") return { what: `Measured on ${"held-out cases"}: overlap ${pct(d.dice)}`, why: `${d.tp} of ${d.tp + d.fn} true nodes found, ${d.fp} other blobs${d.raw_dice !== undefined ? `; network alone ${pct(d.raw_dice)}` : ""}.`, cls: "model" };
      if (d.kind === "gate") return { what: d.published ? "Trained weights passed the check" : "Trained weights held back", why: `Agreement with her answers: new ${pct(d.student)}, current ${pct(d.current)}.`, cls: "model" };
      if (d.kind === "firstlook") return { what: `First look scored: ${d.case}`, why: `Before she started, the model had ${d.tp} of ${d.tp + d.fn} nodes and ${d.fp} extra candidates.`, cls: "model" };
    }
    return { what: c, why: "", cls: "" };
  }

  let shownVisit = -2;
  function renderPanel() {
    if (cur < 0 || !entries.length) return;
    const e = entries[cur], vi = visitOf(cur);
    const dsc = describe(cur);
    $("now-what").textContent = dsc.what; $("now-why").textContent = dsc.why;
    const b = $("banner"); b.className = dsc.cls; b.innerHTML = "";
    const strong = document.createElement("b"); strong.textContent = dsc.what; b.appendChild(strong);
    $("r-step").textContent = `${cur + 1} of ${entries.length}`;
    $("r-time").textContent = clock(e.t);
    box("scrub").value = String(cur);
    $("case-label").textContent = vi >= 0 ? `${visits[vi].case_id} · visit ${vi + 1} of ${visits.length}` : "—";
    let ver: Data | undefined;
    for (let j = cur; j >= 0 && !ver; j--) ver = entries[j].data.versions;
    $("model-label").textContent = model(ver);
    box("show-cand").checked = candOn();
    $("cand-note").textContent = candOverride === null ? (candLogged ? "" : "(hidden in the session here)") : "(your choice)";
    if (vi !== shownVisit) { shownVisit = vi; renderVisits(vi); renderActs(vi); }
    for (const id of ["visits", "acts"]) {
      for (const tr of Array.from($(id).querySelectorAll("tr[data-i]")) as HTMLElement[]) {
        const on = id === "visits" ? Number(tr.dataset.v) === vi : Number(tr.dataset.i) === cur;
        tr.classList.toggle("cur", on);
        if (on) keepInList(tr);
      }
    }
    drawChart();
  }
  /** Scroll a row into view inside its own list only (scrollIntoView would move the whole panel). */
  const keepInList = (tr: HTMLElement) => {
    const list = tr.closest(".list") as HTMLElement | null;
    if (!list) return;
    const top = tr.offsetTop, bottom = top + tr.offsetHeight;
    if (top < list.scrollTop + 22) list.scrollTop = Math.max(0, top - 22);
    else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
  };
  const row = (cells: (string | [string, string])[], i: number, extra: Record<string, string> = {}) => {
    const tr = document.createElement("tr");
    tr.dataset.i = String(i);
    for (const [k, v] of Object.entries(extra)) tr.dataset[k] = v;
    for (const c of cells) {
      const td = document.createElement("td");
      if (Array.isArray(c)) { td.textContent = c[0]; td.className = c[1]; } else td.textContent = c;
      tr.appendChild(td);
    }
    tr.onclick = () => { setPlaying(false); seek(i); };
    return tr;
  };
  const head = (names: [string, string][]) => {
    const tr = document.createElement("tr");
    for (const [n, cls] of names) { const th = document.createElement("th"); th.textContent = n; th.className = cls; tr.appendChild(th); }
    return tr;
  };
  function renderVisits(vi: number) {
    const t = $("visits"); t.innerHTML = "";
    t.appendChild(head([["", "n"], ["case", ""], ["network", "n"], ["kept", "n"], ["removed", "n"], ["passed", "n"]]));
    visits.forEach((v, k) => {
      const ver = entries[v.open].data.versions;
      t.appendChild(row([[String(k + 1), "n"], v.case_id, [`v${ver?.backbone ?? 0}`, "n"], [String(v.kept), "n kept"], [String(v.removed), "n rm"], [String(v.skipped), "n skip"]], v.open, { v: String(k) }));
    });
    $("visits-n").textContent = `${visits.length} visits, ${new Set(visits.map((v) => v.case_id)).size} cases`;
  }
  function renderActs(vi: number) {
    const t = $("acts"); t.innerHTML = "";
    if (vi < 0) { $("acts-n").textContent = ""; return; }
    const v = visits[vi];
    t.appendChild(head([["time", "n"], ["what she did", ""], ["model p", "n"], ["size", "n"]]));
    let n = 0;
    for (let i = v.open; i <= v.end; i++) {
      const e = entries[i], c = cmdOf(e);
      if (e.op.id !== v.case_id && c !== "model") continue;
      let what: [string, string] | null = null;
      if (c === "open") what = ["opened", ""];
      else if (c === "close") what = [e.data.complete && e.op.args.complete ? "marked complete" : "left the case", ""];
      else if (c === "model") what = [`new network v${e.data.versions?.backbone}`, ""];
      else if (c === "note" && e.op.args.kind === "skip") what = ["passed over", "skip"];
      else if (c === "answer" && !e.data.error) {
        const verb = e.op.args.verb;
        const qq = questionOf(i);
        const tuned = verb === "confirm" && qq && qq.level !== e.op.args.level;
        what = verb === "paint" ? [e.op.args.note?.tool ? `outlined (${e.op.args.note.tool})` : e.op.args.value ? "painted a node" : "painted not a node", e.op.args.value ? "kept" : "rm"]
          : verb === "remove" ? ["removed", "rm"] : [tuned ? `kept, extent to p ≥ ${fmtP(pLo(e.op.args.level))}` : "kept", "kept"];
      }
      if (!what) continue;
      const qq = c === "answer" || c === "note" ? questionOf(i) : null;
      t.appendChild(row([[clock(e.t), "n"], what, [qq ? fmtP(qq.p) : "", "n"], [qq ? ml(qq.ml) : "", "n"]], i));
      n++;
    }
    $("acts-n").textContent = `${v.answers} answers`;
  }

  // ── the chart: held-out overlap against reader time ────────────────────────
  const chart = $("chart") as HTMLCanvasElement;
  const SERIES: { key: "dice" | "raw"; color: string }[] = [{ key: "dice", color: "#338ced" }, { key: "raw", color: "#e76624" }];
  const PAD = { l: 34, r: 10, t: 8, b: 20 };
  const chartXY = () => {
    const w = chart.clientWidth, h = chart.clientHeight;
    return { w, h, x: (min: number) => PAD.l + (w - PAD.l - PAD.r) * min / tMax, y: (v: number) => PAD.t + (h - PAD.t - PAD.b) * (1 - v) };
  };
  function drawChart() {
    fit(chart);
    const g = chart.getContext("2d")!, r = chart.width / Math.max(1, chart.clientWidth);
    g.setTransform(r, 0, 0, r, 0, 0);
    const { w, h, x, y } = chartXY();
    g.clearRect(0, 0, w, h);
    g.font = "10px -apple-system, sans-serif"; g.textBaseline = "middle";
    for (const v of [0, 0.5, 1]) {
      g.strokeStyle = "#232c3b"; g.lineWidth = 1; g.beginPath(); g.moveTo(PAD.l, y(v)); g.lineTo(w - PAD.r, y(v)); g.stroke();
      g.fillStyle = "#9fb3d0"; g.textAlign = "right"; g.fillText(pct(v), PAD.l - 5, y(v));
    }
    g.textAlign = "center"; g.textBaseline = "alphabetic";
    const stepMin = tMax > 120 ? 60 : tMax > 30 ? 15 : tMax > 8 ? 5 : 1;
    for (let m = 0; m <= tMax + 1e-6; m += stepMin) g.fillText(`${m} min`, x(m), h - 5);
    if (!evals.length) { g.fillStyle = "#9fb3d0"; g.textAlign = "left"; g.fillText("no held-out measurements in this log", PAD.l + 6, PAD.t + 14); }
    for (const s of SERIES) {
      const pts = evals.filter((p) => p[s.key] !== undefined);
      if (!pts.length) continue;
      g.strokeStyle = s.color; g.lineWidth = 2; g.lineJoin = "round"; g.beginPath();
      pts.forEach((p, k) => { const X = x(p.min), Y = y(p[s.key] as number); if (k) g.lineTo(X, Y); else g.moveTo(X, Y); });
      g.stroke();
      g.fillStyle = s.color;
      for (const p of pts) { g.beginPath(); g.arc(x(p.min), y(p[s.key] as number), 2.5, 0, Math.PI * 2); g.fill(); }
    }
    if (cur >= 0) {
      const X = x((entries[cur].t - t0()) / 60000);
      g.strokeStyle = "#dfe7f3"; g.lineWidth = 1; g.beginPath(); g.moveTo(X, PAD.t); g.lineTo(X, h - PAD.b); g.stroke();
    }
    $("chart-sub").textContent = evals.length ? `${evals.length} measurements` : "";
  }
  chart.addEventListener("mousemove", (ev) => {
    const tip = $("chart-tip");
    if (!evals.length) return;
    const r = chart.getBoundingClientRect(), { x } = chartXY();
    let best = evals[0];
    for (const p of evals) if (Math.abs(x(p.min) - (ev.clientX - r.left)) < Math.abs(x(best.min) - (ev.clientX - r.left))) best = p;
    const d = best.d;
    tip.textContent = `${best.min} min · live ${pct(best.dice)}${best.raw !== undefined ? ` · network alone ${pct(best.raw)}` : ""} · ${d.tp} of ${d.tp + d.fn} nodes found · ${d.fp} other blobs`;
    tip.style.display = "block";
    tip.style.left = `${Math.min(ev.clientX + 12, innerWidth - tip.offsetWidth - 8)}px`; tip.style.top = `${ev.clientY - 30}px`;
  });
  chart.addEventListener("mouseleave", () => { $("chart-tip").style.display = "none"; });

  // ── live: the reader's own actions ─────────────────────────────────────────
  //
  // The page stays a follower of the log. An action is posted with reply="log", the new
  // entries are pulled, and show() draws them exactly as a replay would. The two verbs are
  // LNQ Annotate's: remove a candidate that is not a node, or keep one at the extent that
  // fits (the slider asks the server what the candidate would be at another level).
  let user = "";
  // Outlining a node the model does not offer (her first cases): a prompt tool on the server
  // turns a box or a click into an outline. Kept outlines are painted answers that name the tool.
  let outlining = false;
  let outline: { ref: Ref; count: number; ml: number; prompts: number; tool: Data } | null = null;
  let drag: { o: Orientation; a: number[]; b: number[] } | null = null;
  let altDown = false;
  let pick: { q: Question | null; seed: number[]; level: number; shownLevel: number; peak: number; ml: number; voxels: number } | null = null;
  let busy = false;
  const TICKS = 1000, SLIDER_LO = 1e-6;
  const liveCase = (): string => {
    // the case the server has open for her: the last visit, unless it was closed
    if (!visits.length) return "";
    const v = visits[visits.length - 1];
    for (let i = entries.length - 1; i > v.open; i--) if (cmdOf(entries[i]) === "close" && entries[i].op.id === v.case_id) return "";
    return v.case_id;
  };
  const questions = (): Question[] => {
    const c = liveCase();
    for (let i = entries.length - 1; i >= 0; i--) {
      if (entries[i].op.id === c && entries[i].data.questions) return entries[i].data.questions as Question[];
    }
    return [];
  };
  const rev = (): number | undefined => {
    const c = liveCase();
    for (let i = entries.length - 1; i >= 0; i--) if (entries[i].op.id === c && entries[i].data.rev !== undefined) return entries[i].data.rev;
    return undefined;
  };
  async function pull() {
    const after = entries.length ? entries[entries.length - 1].seq : 0;
    const more: Entry[] = await getJson(`oplog/entries?after=${after}`);
    if (!more.length) return;
    entries.push(...more);
    reindex();
    shownVisit = -2;
  }
  const act = async (what: string, fn: () => Promise<void>) => {
    if (busy) return;
    busy = true; status(what + "…");
    try { await fn(); } catch (err) { console.error(err); status(String((err as Error).message ?? err), true); }
    busy = false; renderLive();
  };
  const latest = async () => { await pull(); await seek(entries.length - 1); };
  async function setPick(seed: number[], level: number | null, qq: Question | null, snap = false) {
    const c = liveCase();
    if (!c) return;
    const pv = await postJson(`cases/${c}/preview`, { seed, level, snap });
    if (!pv.voxels.count) { status("nothing there at that level"); return; }
    mark(now, NOW, false);
    now = await blob(pv.voxels); mark(now, NOW, true);
    pick = { q: qq, seed: pv.seed, level: pv.level, shownLevel: pick && pick.seed.join() === pv.seed.join() ? pick.shownLevel : pv.level, peak: pv.peak_code, ml: pv.ml, voxels: pv.voxels.count };
    focusOn(pv.seed, "#ffffff");
    renderLive(); drawAll();
  }
  const selectQuestion = (qq: Question) => act("looking", async () => {
    if (cur !== entries.length - 1) await seek(entries.length - 1);
    pick = null;
    await setPick(qq.seed, qq.level, qq);
    postJson(`cases/${liveCase()}/note`, { kind: "look", question: qq.id, user }).catch(() => {});
  });
  const stepQuestion = (d: number) => {
    const qs = questions();
    if (!qs.length) return;
    const k = pick?.q ? qs.findIndex((x) => x.id === pick!.q!.id) : -1;
    selectQuestion(qs[Math.max(0, Math.min(qs.length - 1, k < 0 ? 0 : k + d))]);
  };
  let extentTimer = 0;
  const onExtent = () => {
    if (!pick) return;
    const level = Math.min(pick.peak, sliderToCode(Number(box("extent").value), TICKS, SLIDER_LO));
    clearTimeout(extentTimer);
    extentTimer = setTimeout(() => act("extent", async () => {
      await setPick(pick!.seed, level, pick!.q);
      postJson(`cases/${liveCase()}/note`, { kind: "extent", question: pick!.q?.id, level, user }).catch(() => {});
    }), 90);
  };
  const answer = (verb: "confirm" | "remove") => act(verb === "remove" ? "removing" : "keeping", async () => {
    if (!pick) return;
    const c = liveCase();
    // a removal is about the candidate as she was shown it, not as the slider left it
    const level = verb === "remove" ? pick.shownLevel : pick.level;
    const r = await postJson(`cases/${c}/answer`, { verb, seed: pick.seed, level, question: pick.q?.id, have: rev(), user, reply: "log" });
    await latest();
    if (r.error) { status(r.error === "stale" ? "the picture had changed: look again" : r.error, true); return; }
    const qs = questions();
    if (qs.length && box("auto-next").checked) setTimeout(() => selectQuestion(qs[0]), 500);
  });
  const passOver = () => act("passing", async () => {
    if (!pick) return;
    // A pass is told to the server, which then leaves this candidate out of the list (until
    // new weights redraw it). The seed is the candidate's own, not where the slider left it.
    const seed = pick.q?.seed ?? pick.seed, was = pick.q?.id;
    const before = questions(), k = was ? before.findIndex((x) => x.id === was) : -1;
    const after = before[k + 1]?.id;
    await postJson(`cases/${liveCase()}/answer`, { verb: "pass", seed, level: pick.shownLevel, question: was, user, reply: "log" });
    await latest();
    const qs = questions(), next = qs.find((x) => x.id === after) ?? qs[0];
    if (next) setTimeout(() => selectQuestion(next), 100);
  });
  const undoLast = () => act("undoing", async () => {
    const c = liveCase();
    const voided = new Set(entries.filter((e) => cmdOf(e) === "undo" && e.op.id === c).map((e) => e.op.args.target));
    const last = [...entries].reverse().find((e) => cmdOf(e) === "answer" && e.op.id === c && !e.data.error && !voided.has(e.data.event));
    if (!last) { status("nothing to undo in this case"); return; }
    await postJson(`cases/${c}/undo`, { event_id: last.data.event, have: rev(), user, reply: "log" });
    await latest();
  });
  const openNext = () => act("choosing the next case", async () => {
    const c = liveCase();
    if (c) await postJson(`cases/${c}/close`, { user, reply: "log" });
    const nx = await getJson(`next${c ? `?current=${c}` : ""}`);
    if (!nx.case_id) { await latest(); status("no case left"); return; }
    status(`opening ${nx.case_id}…`);
    await postJson(`cases/${nx.case_id}/open`, { user, reply: "log" });
    candOverride = null;
    await latest();
  });
  const closeCase = (complete: boolean) => act(complete ? "marking complete" : "leaving", async () => {
    const c = liveCase();
    if (!c) return;
    if (complete && !confirm("Mark this case complete? Everything not kept counts as background, so do this only when no node in the scan is missing.")) return;
    await postJson(`cases/${c}/close`, { complete, user, reply: "log" });
    await latest();
  });
  const setOutlining = (on: boolean) => {
    outlining = on && promptTool;
    document.body.classList.toggle("outlining", outlining);
    $("b-outline").classList.toggle("on", outlining);
    if (!outlining) discardOutline();
  };
  const sendPrompt = (body: Data) => act("outlining", async () => {
    if (cur !== entries.length - 1) await seek(entries.length - 1);
    const r = await postJson(`cases/${liveCase()}/prompt`, body);
    mark(now, NOW, false);
    now = await blob(r.voxels); mark(now, NOW, true);
    outline = { ref: r.voxels, count: r.count, ml: r.ml, prompts: r.prompts, tool: r.tool };
    pick = null;
    drawAll();
  });
  const NORMAL: Record<Orientation, number> = { sagittal: 0, coronal: 1, axial: 2 };
  function finishDrag() {
    const d = drag!; drag = null;
    const n = NORMAL[d.o];
    const lo = d.a.map((v, a) => Math.min(v, d.b[a])), hi = d.a.map((v, a) => Math.max(v, d.b[a]));
    lo[n] = hi[n] = d.a[n];
    const small = lo.every((v, a) => a === n || hi[a] - v <= 2);
    if (small) sendPrompt({ kind: "click", at: d.a, positive: !altDown, new: !outline });
    else sendPrompt({ kind: "box", lo, hi, new: true });
    drawAll();
  }
  const keepOutline = () => act("keeping", async () => {
    if (!outline) return;
    const o = outline; outline = null;
    await postJson(`cases/${liveCase()}/answer`, { verb: "paint", value: 1, voxels_ref: o.ref, user, reply: "log",
      note: { ...o.tool, prompts: o.prompts } });
    await latest();
  });
  function discardOutline() {
    if (!outline) return;
    outline = null;
    mark(now, NOW, false); now = null;
    renderLive(); drawAll();
  }
  function renderLive() {
    if (!live) return;
    $("outline-box").style.display = outline ? "" : "none";
    if (outline) $("outline-title").textContent = `Outline · ${ml(outline.ml)} · ${outline.prompts} prompt${outline.prompts === 1 ? "" : "s"} · ${outline.tool.tool}`;
    $("b-outline").style.display = promptTool && liveCase() ? "" : "none";
    const c = liveCase(), qs = c ? questions() : [];
    $("live-none").style.display = c ? "none" : "";
    $("live-case").style.display = c ? "" : "none";
    $("b-next").textContent = c ? "leave, next case" : (visits.length ? "next case" : "start: open the first case");
    const t = $("cands"); t.innerHTML = "";
    if (c) {
      t.appendChild(head([["", "n"], ["candidate", ""], ["model p", "n"], ["size", "n"], ["doubt", "n"]]));
      qs.forEach((x, k) => {
        const tr = row([[String(k + 1), "n"], x.kind === "whisper" ? "faint: missed?" : "shown", [fmtP(x.p), "n"], [ml(x.ml), "n"], [x.score.toFixed(2), "n"]], -1);
        tr.onclick = () => selectQuestion(x);
        tr.classList.toggle("cur", !!pick?.q && pick.q.id === x.id);
        t.appendChild(tr);
      });
      const lastData = [...entries].reverse().find((e) => e.op.id === c && e.data.questions_total !== undefined)?.data;
      $("cands-n").textContent = `${lastData?.questions_total ?? qs.length} to judge`;
    }
    $("pick-box").style.display = pick ? "" : "none";
    if (pick) {
      $("pick-title").textContent = `${pick.q ? (pick.q.kind === "whisper" ? "A faint candidate" : "A candidate") : "This blob"} · ${ml(pick.ml)}`;
      $("pick-level").textContent = `p ≥ ${fmtP(pLo(pick.level))}${pick.level !== pick.shownLevel ? ` (shown at ${fmtP(pLo(pick.shownLevel))})` : ""}`;
      if (document.activeElement !== box("extent")) box("extent").value = String(codeToSlider(pick.level, TICKS, SLIDER_LO));
    }
    for (const id of ["b-keep", "b-remove", "b-pass", "b-undo", "b-complete", "b-next"]) ($(id) as HTMLButtonElement).disabled = busy;
  }
  function liveKey(ev: KeyboardEvent): boolean {
    const k = ev.key;
    if (k === "a" && promptTool) { setOutlining(!outlining); return true; }
    if (outline && k === "Enter") { keepOutline(); return true; }
    if (outline && k === "Escape") { discardOutline(); return true; }
    if (k === "n") { stepQuestion(1); return true; }
    if (k === "p") { stepQuestion(-1); return true; }
    if (k === "Enter" && pick) { answer("confirm"); return true; }
    if (k === "r" && pick) { answer("remove"); return true; }
    if (k === "Escape" && pick) { passOver(); return true; }
    if (k === "u") { undoLast(); return true; }
    if (k === "End") { seek(entries.length - 1); return true; }
    return false;
  }
  let promptTool = false;
  if (live) {
    try { promptTool = !!(await getJson("prompt")).available; } catch { promptTool = false; }
    globalThis.addEventListener("keydown", (ev) => { if (ev.key === "Alt") altDown = true; });
    globalThis.addEventListener("keyup", (ev) => { if (ev.key === "Alt") altDown = false; });
    $("b-outline").onclick = () => setOutlining(!outlining);
    $("b-outline-keep").onclick = keepOutline;
    $("b-outline-discard").onclick = discardOutline;
    try { user = (await (await fetch("auth/me")).json()).user ?? ""; } catch { user = ""; }
    user ||= q.get("user") ?? "reader";
    $("who").textContent += ` · ${user}`;
    box("extent").max = String(TICKS);
    box("extent").oninput = onExtent;
    $("b-keep").onclick = () => answer("confirm");
    $("b-remove").onclick = () => answer("remove");
    $("b-pass").onclick = passOver;
    $("b-undo").onclick = undoLast;
    $("b-next").onclick = openNext;
    $("b-complete").onclick = () => closeCase(true);
    // a click on a view picks the blob under it, listed or not
    for (const o of ORIENTS) {
      ov[o].addEventListener("click", (ev) => {
        if (!liveCase() || busy || ev.shiftKey || outlining) return;
        const r = ov[o].getBoundingClientRect();
        const ras = slice.viewToRas(o, off[o], (ev.clientX - r.left) / r.width, (ev.clientY - r.top) / r.height, r.width / r.height);
        const ijk = rasToIjk(ras);
        if (ijk.some((v, a) => v < 0 || v >= dims[a])) return;
        const qs = questions();
        const hit = qs.find((x) => x.bbox && ijk.every((v, a) => v >= x.bbox!.lo[a] && v <= x.bbox!.hi[a]));
        act("looking", async () => { pick = null; if (hit) await setPick(hit.seed, hit.level, hit); else await setPick(ijk, null, null, true); });
      });
    }
  }

  // ── controls ───────────────────────────────────────────────────────────────
  const wl = $("wl-preset") as HTMLSelectElement;
  for (const name of Object.keys(CT_PRESETS)) { const o = document.createElement("option"); o.value = o.textContent = name; wl.appendChild(o); }
  if (Object.keys(CT_PRESETS).some((n) => /soft|mediast/i.test(n))) wl.value = Object.keys(CT_PRESETS).find((n) => /soft|mediast/i.test(n))!;
  wl.onchange = () => { applyWL(); wl.blur(); drawAll(); };
  box("scrub").max = String(Math.max(0, entries.length - 1));
  box("scrub").oninput = () => { setPlaying(false); seek(Number(box("scrub").value)); };
  const stepBy = (d: number) => { setPlaying(false); seek(cur + d); };
  const caseBy = (d: number) => {
    setPlaying(false);
    const vi = visitOf(cur);
    const k = Math.max(0, Math.min(visits.length - 1, vi < 0 ? 0 : d < 0 && cur > visits[vi].open ? vi : vi + d));
    if (visits.length) seek(visits[k].open);
  };
  $("b-back").onclick = () => stepBy(-1);
  $("b-fwd").onclick = () => stepBy(1);
  $("b-prev-case").onclick = () => caseBy(-1);
  $("b-next-case").onclick = () => caseBy(1);
  $("b-play").onclick = () => setPlaying(!playing);
  box("show-cand").onchange = () => {
    candOverride = box("show-cand").checked; writePalette(); renderPanel(); drawAll();
    // her own switch is part of the record: the candidates are optional in her first cases
    if (live && liveCase() && cur === entries.length - 1) {
      const on = candOverride;
      act("display", async () => { await postJson(`cases/${liveCase()}/note`, { kind: "display", candidates: on, user }); candOverride = null; await latest(); });
    }
  };
  for (const id of ["show-heat", "show-kept", "show-removed", "show-truth"]) box(id).onchange = () => { writePalette(); drawAll(); };
  box("follow").onchange = () => { if (!box("follow").checked) wholeView(); drawAll(); };
  const toggle = (id: string) => { box(id).checked = !box(id).checked; box(id).dispatchEvent(new Event("change")); };
  globalThis.addEventListener("keydown", (ev) => {
    if (ev.target instanceof HTMLSelectElement || ev.metaKey || ev.ctrlKey) return;
    const k = ev.key;
    if (live && liveKey(ev)) return;
    if (k === " ") { ev.preventDefault(); setPlaying(!playing); }
    else if (k === "ArrowRight") { ev.preventDefault(); stepBy(1); }
    else if (k === "ArrowLeft") { ev.preventDefault(); stepBy(-1); }
    else if (k === "]") caseBy(1);
    else if (k === "[") caseBy(-1);
    else if (k === "c") toggle("show-cand");
    else if (k === "h") toggle("show-heat");
    else if (k === "t") toggle("show-truth");
    else if (k === "z") toggle("follow");
  });

  // for tests and scripted captures
  Object.assign(globalThis, { lnqTrainer: { entries, visits, seek, state: () => ({ cur, caseId, playing, displayBand, levels, candOn: candOn(), live, busy, pick, liveCase: live ? liveCase() : "" }), seg: () => seg, describe,
    live: live ? { setOutlining, sendPrompt, keepOutline, discardOutline, outline: () => outline, promptTool: () => promptTool, openNext, selectQuestion, stepQuestion, answer, passOver, undoLast, closeCase, questions, setExtent: (level: number) => { box("extent").value = String(codeToSlider(level, TICKS, SLIDER_LO)); onExtent(); } } : null } });

  const want = Number(q.get("seq") ?? 0);
  const start = live ? entries.length - 1 : want ? Math.max(0, entries.findIndex((e) => e.seq >= want)) : (visits[0]?.open ?? 0);
  if (!entries.length) { $("banner").textContent = "Nothing done in this session yet. Open the first case to start."; status("ready"); renderLive(); return; }
  await seek(start);
}

main().catch((e) => { console.error(e); status(String(e?.message ?? e), true); });
