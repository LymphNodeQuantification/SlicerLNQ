/**
 * LNQ review viewer: one case at full resolution, 4-up.
 *
 * Interaction is SlicerLive's, not ours: attachSliceControls and attachCameraControls are
 * the shared bindings every MPR/3D demo uses (faithful ports of vtkMRMLSliceIntersectionWidget
 * and vtkMRMLCameraWidget), and the shift+hover crosshair composes createCrosshair with
 * SliceRenderer.viewToRas / SceneRenderer.pick the same way examples/spine does. The only
 * LNQ-specific parts here are the threshold, the CT presets and the layer toggles.
 *
 *   slice : wheel = step · ctrl/⌘+wheel = zoom · left-drag = scroll · shift+left or
 *           middle-drag = pan · right-drag = zoom · shift+hover = crosshair (links views)
 *   3d    : left = rotate · shift+left or middle = pan · right or wheel = zoom ·
 *           ctrl+left = spin · shift+hover = crosshair (GPU pick)
 *
 * URL: lnq-review.html?case=MED_LYMPH_001&anatomy=mediastinal-v1[&root=/data]
 */
import { initDevice } from "@slicerlive/render/device.ts";
import { SceneRenderer } from "@slicerlive/render/scene-renderer.ts";
import { SliceRenderer, slicerDefaultOffset01, type Orientation } from "@slicerlive/render/slice-renderer.ts";
import { SliceInteractor } from "@slicerlive/render/slice-interactor.ts";
import { attachSliceControls } from "@slicerlive/render/demos/slice-control.ts";
import { attachCameraControls, framedCamera } from "@slicerlive/render/demos/camera-control.ts";
import { createCrosshair, drawCross, rasToScreen3D } from "@slicerlive/render/demos/crosshair.ts";
import type { Vec3 } from "@slicerlive/render/mat4.ts";
import {
  CT_PRESETS, LABEL_CSS, LABEL_NAMES, loadReviewScene, type ReviewScene,
  sliderToThreshold, SLIDER_TICKS, THRESHOLD_PRESETS, thresholdToSlider,
} from "./lnq-review-scene.ts";
import {
  infernoLUT, NIH_FILL_2D, NIH_OUTLINE_2D, PRED_FILL_2D, PROB_FG_OPACITY,
  windowLevelFromThreshold,
} from "./lnq-layers.ts";

const ORIENTS: Orientation[] = ["axial", "coronal", "sagittal"];
const $ = (id: string) => document.getElementById(id)!;
const cvOf = (id: string) => $(id) as HTMLCanvasElement;
const status = (m: string, err = false) => {
  const e = $("status"); e.textContent = m; e.style.color = err ? "#ff6b74" : "#9fb3d0";
};

async function main() {
  const q = new URLSearchParams(location.search);
  const caseId = q.get("case") ?? "MED_LYMPH_001";
  const anatomy = q.get("anatomy") ?? "mediastinal-v1";
  const root = q.get("root") ?? "/data";
  $("case-label").textContent = `${caseId} · ${anatomy}`;

  if (!("gpu" in navigator)) {
    status("WebGPU not available — needs Chrome/Edge 113+ or Safari 18+.", true); return;
  }
  const gpu = await initDevice();
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const srgb = (preferred + "-srgb") as GPUTextureFormat;

  const names = [...ORIENTS, "threeD"];
  const cv: Record<string, HTMLCanvasElement> = {};
  const cx: Record<string, GPUCanvasContext> = {};
  const ov: Record<string, HTMLCanvasElement> = {};
  for (const n of names) {
    cv[n] = cvOf("c-" + n);
    ov[n] = cvOf("o-" + n);
    cx[n] = cv[n].getContext("webgpu") as GPUCanvasContext;
    cx[n].configure({ device: gpu.device, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
  }

  let sc: ReviewScene;
  try {
    sc = await loadReviewScene(gpu.device, {
      ct: `${root}/nrrd/${caseId}_0000.nrrd`,
      nih: `${root}/nrrd/${caseId}.nrrd`,
      pred: `${root}/predictions/${anatomy}/${caseId}.nrrd`,
      prob: `${root}/predictions/${anatomy}/${caseId}-prob.nrrd`,
    }, caseId, anatomy, status);
  } catch (e) {
    status(`could not load ${caseId}: ${(e as Error).message}`, true); return;
  }

  // ── renderers ───────────────────────────────────────────────────────────────
  const scene = new SceneRenderer(gpu, srgb);
  scene.build(sc.fields3d);
  scene.setBackground(0.05, 0.06, 0.09);

  // Four independent slice layers, so nothing hides anything else (lnq-layers.ts):
  //   background CT · probability heatmap foreground · NIH overlay (fill+outline) ·
  //   LNQ prediction label layer.
  const slice = new SliceRenderer(gpu, srgb);
  slice.setVolume(sc.p2t, sc.rasLo, sc.rasHi);
  slice.setTextures(sc.ctTex, sc.nihOverlayTex ?? undefined);
  slice.setOverlayOpacity(NIH_FILL_2D);
  slice.setOutlineOpacity(NIH_OUTLINE_2D);
  slice.setLayerLUTs(null, infernoLUT());
  slice.setLabelLayer(sc.predLabelTex, sc.p2t, sc.predLabelTable, PRED_FILL_2D);
  slice.setWindowLevel(350, 40);

  // Legend from the same constants the renderer uses, so the two cannot drift apart.
  for (const [id, name] of Object.entries(LABEL_NAMES)) {
    const row = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = true;
    box.id = Number(id) === 1 ? "show-nih" : "show-pred";
    const sw = document.createElement("span");
    sw.className = "sw";
    sw.style.background = LABEL_CSS[Number(id)];
    row.append(box, sw, document.createTextNode(" " + name));
    $("legend").appendChild(row);
  }

  const camera = framedCamera(sc.focusRAS, sc.focusRadiusMm);
  const sliceIx = new SliceInteractor({ ijkToRAS: sc.ijkToRAS, rasLo: sc.rasLo, rasHi: sc.rasHi });

  // Open on the labels, not the middle of the scan.
  const off: Record<Orientation, number> = {
    axial: 0.5, coronal: 0.5, sagittal: 0.5,
  };
  const jumpTo = (ras: Vec3) => {
    for (const o of ORIENTS) {
      const a = o === "axial" ? 2 : o === "coronal" ? 1 : 0;
      off[o] = Math.max(0, Math.min(1, (ras[a] - sc.rasLo[a]) / (sc.rasHi[a] - sc.rasLo[a])));
    }
  };
  /** Zoom each slice view to the labelled region. setMirrorFrame is SlicerLive's own
   *  "drive pan+zoom from a RAS centre and a field of view in mm" entry point. */
  const frameOnFocus = () => {
    const fov = Math.max(60, sc.focusRadiusMm * 4);
    for (const o of ORIENTS) slice.setMirrorFrame(o, sc.focusRAS, fov, fov);
  };
  jumpTo(sc.focusRAS);

  let showNih = true, showPred = true, showProb = true;

  const fit = (c: HTMLCanvasElement) => {
    const r = Math.min(globalThis.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(c.clientWidth * r)), h = Math.max(1, Math.round(c.clientHeight * r));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  };

  // ── crosshair (2D overlay canvases above the WebGPU ones) ────────────────────
  const xhair = createCrosshair(false);
  const drawXhair = () => {
    for (const n of names) {
      const o = ov[n], c = cv[n];
      if (o.width !== c.width || o.height !== c.height) { o.width = c.width; o.height = c.height; }
      const ctx = o.getContext("2d")!;
      ctx.clearRect(0, 0, o.width, o.height);
      if (!xhair.visible || !xhair.ras) continue;
      if (n === "threeD") {
        const p = rasToScreen3D(
          { position: camera.position, focalPoint: camera.focalPoint, viewUp: camera.viewUp, viewAngle: camera.viewAngle },
          xhair.ras, o.width, o.height);
        if (p) drawCross(ctx, p.x * o.width, p.y * o.height);
      } else {
        const sp = slice.rasToView(n as Orientation, off[n as Orientation], xhair.ras, o.width / o.height);
        if (sp) drawCross(ctx, sp.u * o.width, sp.v * o.height);
      }
    }
  };
  xhair.onChange(drawXhair);

  // ── draw ────────────────────────────────────────────────────────────────────
  const drawSlice = (o: Orientation) => {
    fit(cv[o]);
    slice.setPlane(o, off[o]);
    slice.renderToView(cx[o].getCurrentTexture().createView({ format: srgb }), cv[o].width, cv[o].height);
  };
  const draw3d = () => {
    fit(cv.threeD);
    scene.setCamera(camera.position, camera.focalPoint, camera.viewUp, camera.viewAngle, cv.threeD.width, cv.threeD.height);
    scene.renderToView(cx.threeD.getCurrentTexture().createView({ format: srgb }), cv.threeD.width, cv.threeD.height);
  };
  const drawAll = () => { for (const o of ORIENTS) drawSlice(o); draw3d(); drawXhair(); };

  // ── SlicerLive interaction ──────────────────────────────────────────────────
  for (const o of ORIENTS) {
    attachSliceControls(ov[o], {
      orient: o,
      getSlice: () => slice,
      step: (fwd) => { off[o] = sliceIx.wheel(o, off[o], fwd); },
      redraw: () => { drawSlice(o); drawXhair(); },
      wl: {
        enabled: () => (($("wl-drag") as HTMLInputElement)?.checked ?? false),
        get: () => wl,
        set: (w, l) => { wl = [w, l]; slice.setWindowLevel(w, l); for (const oo of ORIENTS) drawSlice(oo); },
        range: () => sc.ctRange,
      },
    });
  }
  attachCameraControls(ov.threeD, camera, { onChange: () => { draw3d(); drawXhair(); } });

  // shift+hover = crosshair, linking every view. Composed here (as spine does) rather than
  // living in a module, because what a "jump" means is app-specific.
  const isShiftHover = (e: PointerEvent) => e.shiftKey && e.buttons === 0;
  const uvOf = (c: HTMLCanvasElement, e: PointerEvent) => {
    const r = c.getBoundingClientRect();
    return { u: (e.clientX - r.left) / r.width, v: (e.clientY - r.top) / r.height, aspect: r.width / r.height };
  };
  for (const o of ORIENTS) {
    ov[o].addEventListener("pointermove", (e) => {
      if (!isShiftHover(e)) return;
      if (!xhair.visible) xhair.toggle(true);
      const { u, v, aspect } = uvOf(ov[o], e);
      const ras = slice.viewToRas(o, off[o], u, v, aspect);
      xhair.set(ras); jumpTo(ras);
      for (const oo of ORIENTS) drawSlice(oo);
      drawXhair();
    });
  }
  let picking = false, queued: { u: number; v: number } | null = null;
  const pick3d = async (u: number, v: number) => {
    picking = true;
    const ras = await scene.pick(u, v).catch(() => null);
    picking = false;
    if (ras) { xhair.set(ras); jumpTo(ras); for (const oo of ORIENTS) drawSlice(oo); drawXhair(); }
    if (queued) { const qq = queued; queued = null; pick3d(qq.u, qq.v); }
  };
  ov.threeD.addEventListener("pointermove", (e) => {
    if (!isShiftHover(e)) return;
    if (!xhair.visible) xhair.toggle(true);
    const { u, v } = uvOf(ov.threeD, e);
    if (picking) queued = { u, v }; else pick3d(u, v);
  });
  const hideX = () => { if (xhair.visible) { xhair.toggle(false); drawXhair(); } };
  globalThis.addEventListener("keyup", (e) => { if ((e as KeyboardEvent).key === "Shift") hideX(); });
  globalThis.addEventListener("blur", hideX);
  globalThis.addEventListener("resize", drawAll);

  // ── controls ────────────────────────────────────────────────────────────────
  let wl: [number, number] = [350, 40];
  const tSlider = $("threshold") as HTMLInputElement;
  tSlider.max = String(SLIDER_TICKS);
  /**
   * Threshold = display state, exactly as in Slicer (tools.py:135-152): re-window the
   * probability layer and re-point the 3D transfer function. No labelmap is rebuilt and no
   * volume is revisited, so this is a uniform write plus a 1 KB LUT upload.
   */
  const applyThreshold = (t: number, redraw = true) => {
    const t0 = performance.now();
    const [w, l] = windowLevelFromThreshold(t);
    // compositing 2 = "add": below threshold maps to LUT index 0 (black) and contributes
    // nothing, which is what Slicer's SetApplyThreshold shows.
    slice.setForeground(sc.probTex, sc.p2t, w, l, showProb ? PROB_FG_OPACITY : 0, 2);
    sc.setIsoBand(t);
    $("threshold-value").textContent = `p ≥ ${t < 0.001 ? t.toExponential(1) : t.toFixed(3)}`;
    $("voxel-count").textContent =
      `${sc.countAtThreshold(t).toLocaleString()} vox · ${(performance.now() - t0).toFixed(1)} ms`;
    if (redraw) drawAll();
  };
  let pending = 0;
  tSlider.addEventListener("input", () => {
    if (pending) cancelAnimationFrame(pending);
    pending = requestAnimationFrame(() => { pending = 0; applyThreshold(sliderToThreshold(+tSlider.value)); });
  });
  for (const p of THRESHOLD_PRESETS) {
    const b = document.createElement("button");
    b.textContent = p < 0.01 ? p.toExponential(0) : String(p);
    b.onclick = () => { tSlider.value = String(thresholdToSlider(p)); applyThreshold(p); };
    $("threshold-presets").appendChild(b);
  }

  const wlSel = $("wl-preset") as HTMLSelectElement;
  for (const name of Object.keys(CT_PRESETS)) {
    const o = document.createElement("option");
    o.value = name; o.textContent = name;
    if (name === "CT-Abdomen") o.selected = true;
    wlSel.appendChild(o);
  }
  wlSel.onchange = () => {
    let [w, l] = CT_PRESETS[wlSel.value];
    if (w === 0) { const [lo, hi] = sc.ctRange; w = hi - lo; l = (hi + lo) / 2; }
    wl = [w, l];
    slice.setWindowLevel(w, l);
    for (const o of ORIENTS) drawSlice(o);
  };

  const redrawSlices = () => { for (const o of ORIENTS) drawSlice(o); drawXhair(); };
  ($("show-nih") as HTMLInputElement).onchange = (e) => {
    showNih = (e.target as HTMLInputElement).checked;
    slice.setOverlayOpacity(showNih ? NIH_FILL_2D : 0);
    slice.setOutlineOpacity(showNih ? NIH_OUTLINE_2D : 0);
    redrawSlices();
  };
  ($("show-pred") as HTMLInputElement).onchange = (e) => {
    showPred = (e.target as HTMLInputElement).checked;
    slice.setLabelLayer(sc.predLabelTex, sc.p2t, sc.predLabelTable, showPred ? PRED_FILL_2D : 0);
    redrawSlices();
  };
  ($("show-prob") as HTMLInputElement).onchange = (e) => {
    showProb = (e.target as HTMLInputElement).checked;
    applyThreshold(sliderToThreshold(+tSlider.value));
  };
  ($("recenter") as HTMLButtonElement).onclick = () => {
    jumpTo(sc.focusRAS);
    frameOnFocus();
    const c = framedCamera(sc.focusRAS, sc.focusRadiusMm);
    camera.position = c.position; camera.focalPoint = c.focalPoint; camera.viewUp = c.viewUp;
    drawAll();
  };

  // ── go ──────────────────────────────────────────────────────────────────────
  const t0 = THRESHOLD_PRESETS[2];
  tSlider.value = String(thresholdToSlider(t0));
  applyThreshold(t0, false);
  frameOnFocus();
  drawAll();
  status(`${sc.dims.join("×")} full resolution · ${sc.hasProb ? "probability map loaded" : "no probability map"}`);

  // Test seam: web/test/interaction.ts drives real pointer/wheel events and asserts this
  // state actually moves, so a regression like "controls attached under the overlay canvas,
  // which swallows every event" is caught instead of looking fine in a screenshot.
  (globalThis as unknown as { __lnqScene: unknown }).__lnqScene = scene;
  (globalThis as unknown as { __lnq: unknown }).__lnq = {
    offsets: () => ({ ...off }),
    viewState: () => slice.getViewState(),
    camera: () => ({ position: [...camera.position], focalPoint: [...camera.focalPoint] }),
    crosshair: () => (xhair.visible ? xhair.ras : null),
    windowLevel: () => [...wl],
  };
}

main().catch((e) => status(String(e), true));
