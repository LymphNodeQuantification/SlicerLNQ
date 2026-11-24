/**
 * LNQ review scene: the case's ORIGINAL volumes at full resolution, arranged into the
 * layers LNQReview uses (see lnq-layers.ts for the recipe and where each value comes from).
 *
 * Nothing is cropped or resampled. A 512x512x666 CT is ~187 MB gzipped and ~698 MB as f32;
 * measured here the adapter reports maxBufferSize 2147 MB and the upload takes ~1.3 s.
 *
 * The threshold is DISPLAY state, not data. Slicer re-windows the probability volume's
 * display node (`SetWindowLevelMinMax(threshold, 1.0)`) rather than recomputing a labelmap,
 * which is why its slider is instant. This follows that: changing the threshold writes one
 * window/level uniform and one 1 KB transfer-function LUT. No voxels are revisited, nothing
 * is re-baked, and nothing is re-uploaded.
 */
import { loadNrrd } from "@slicerlive/render/nrrd.ts";
import { createScalarTexture } from "@slicerlive/render/textures.ts";
import { bakeColorizeRGBA } from "@slicerlive/render/bake.ts";
import { ImageField, RGBAVolumeField } from "@slicerlive/render/fields.ts";
import {
  patientToTextureFromIjkToRAS, spacingFromIjkToRAS, volumeAABBFromIjkToRAS,
  type Mat4, type Vec3,
} from "@slicerlive/render/mat4.ts";
import {
  isoBandLUT, NIH_COLOR, PRED_COLOR, SURFACE_3D_OPACITY,
} from "./lnq-layers.ts";

/** CT window/level presets, matching LNQReview.py's Display combo. */
export const CT_PRESETS: Record<string, [number, number]> = {
  "CT-Abdomen": [350, 40],
  "CT-Soft tissue": [400, 50],
  "CT-Lung": [1500, -600],
  "CT-Bone": [1800, 400],
  "CT-Mediastinum": [350, 50],
  "Full range": [0, 0],
};

export const THRESHOLD_PRESETS = [0.001, 0.01, 0.1, 0.3, 0.5];

export const LABEL_NIH = 1;
export const LABEL_PRED = 2;

/**
 * The NIH lymph-node segmentations shipped with the IDC collection are a reference
 * annotation, NOT ground truth -- their quality is uneven, and calling them ground truth in
 * the UI would prejudge the comparison a reviewer is here to make.
 */
export const LABEL_NAMES: Record<number, string> = {
  [LABEL_NIH]: "NIH annotator",
  [LABEL_PRED]: "LNQ prediction",
};
export const LABEL_CSS: Record<number, string> = {
  [LABEL_NIH]: hex(NIH_COLOR),
  [LABEL_PRED]: hex(PRED_COLOR),
};
function hex(c: [number, number, number]) {
  return "#" + c.map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("");
}

export interface CasePaths {
  ct: string;
  /** The NIH reference annotation shipped with the collection — not ground truth. */
  nih?: string;
  pred: string;
  prob?: string;
}

export interface ReviewScene {
  caseId: string;
  anatomy: string;
  dims: Vec3;
  spacing: Vec3;
  ijkToRAS: number[];
  p2t: Mat4;
  rasLo: Vec3;
  rasHi: Vec3;
  ctTex: GPUTexture;
  ctRange: [number, number];
  /** Probability volume as a scalar texture — the slice FOREGROUND layer. */
  probTex: GPUTexture | null;
  /** NIH annotation, baked rgba — the slice OVERLAY layer (fill + outline). */
  nihOverlayTex: GPUTexture | null;
  /** LNQ prediction labelmap + table — the slice LABEL layer. */
  predLabelTex: GPUTexture | null;
  predLabelTable: Uint8Array;
  /** 3D: probability iso-band, and the two segmentations as surfaces. */
  probField: ImageField | null;
  surfacesField: RGBAVolumeField | null;
  fields3d: Array<ImageField | RGBAVolumeField>;
  hasProb: boolean;
  focusRAS: Vec3;
  focusRadiusMm: number;
  /** Voxels at or above a threshold (from a precomputed histogram — no volume rescan). */
  countAtThreshold(t: number): number;
  /** Update only the 3D iso-band. The slice threshold is a window/level the caller sets. */
  setIsoBand(t: number): void;
  dispose(): void;
}

export async function loadReviewScene(
  dev: GPUDevice,
  paths: CasePaths,
  caseId: string,
  anatomy: string,
  onProgress?: (msg: string) => void,
): Promise<ReviewScene> {
  onProgress?.("loading CT (full resolution)…");
  const ct = await loadNrrd(paths.ct);
  const dims = ct.dims as Vec3;
  const n = dims[0] * dims[1] * dims[2];

  onProgress?.(`CT ${dims.join("×")} — loading LNQ prediction…`);
  const pred = await loadNrrd(paths.pred);
  const nih = paths.nih
    ? (onProgress?.("loading NIH annotation…"), await loadNrrd(paths.nih).catch(() => null))
    : null;
  const prob = paths.prob
    ? (onProgress?.("loading probability map…"), await loadNrrd(paths.prob).catch(() => null))
    : null;

  for (const [name, v] of Object.entries({ pred, nih, prob })) {
    if (v && (v.dims[0] !== dims[0] || v.dims[1] !== dims[1] || v.dims[2] !== dims[2])) {
      throw new Error(`${name} dims ${v.dims} != CT ${dims}; refusing to overlay mismatched grids`);
    }
  }

  const spacing = spacingFromIjkToRAS(ct.ijkToRAS) as Vec3;
  const p2t = patientToTextureFromIjkToRAS(ct.ijkToRAS, dims);
  const [rasLo, rasHi] = volumeAABBFromIjkToRAS(ct.ijkToRAS, dims);

  onProgress?.("uploading CT…");
  const ctTex = createScalarTexture(dev, ct.data as Float32Array<ArrayBuffer>, dims);
  const ctRange = ct.range;
  (ct as { data: Float32Array | null }).data = null;

  // ── probability: one texture for the slice foreground, one field for the 3D iso-band ──
  let probTex: GPUTexture | null = null;
  let probField: ImageField | null = null;
  let hist: Float64Array | null = null;
  if (prob) {
    onProgress?.("uploading probability map…");
    probTex = createScalarTexture(dev, prob.data as Float32Array<ArrayBuffer>, dims);
    probField = new ImageField(dev, prob.data, dims, spacing, isoBandLUT(THRESHOLD_PRESETS[2]), {
      clim: [0, 1],
      ijkToRAS: ct.ijkToRAS,
      opacityUnitDistance: Math.min(...spacing),
      shade: [0.35, 0.65, 0.10, 20],      // LNQReview.py:528-531
    });
    // Cumulative histogram, so the voxel readout costs a table lookup rather than a rescan
    // of 175 M voxels on every slider tick.
    hist = new Float64Array(1025);
    for (let i = 0; i < n; i++) hist[Math.min(1024, (prob.data[i] * 1024) | 0)]++;
    for (let b = 1023; b >= 0; b--) hist[b] += hist[b + 1];
    (prob as { data: Float32Array | null }).data = null;
  }

  // ── segmentations: threshold-independent, so baked exactly once ──
  const nihMask = nih ? toMask(nih.data) : null;
  const predMask = toMask(pred.data);
  if (nih) (nih as { data: Float32Array | null }).data = null;
  (pred as { data: Float32Array | null }).data = null;

  onProgress?.("building overlays…");
  // NIH goes through the rgba overlay slot, the only layer with a fill+outline pair.
  let nihOverlayTex: GPUTexture | null = null;
  if (nihMask) {
    const pal = new Float32Array(256 * 4);
    pal.set([...NIH_COLOR, 1.0], LABEL_NIH * 4);
    nihOverlayTex = bakeColorizeRGBA(dev, nihMask, dims, pal, 1.5);
  }

  // The prediction goes through the label slot, so it composites independently and is never
  // hidden by the NIH layer.
  const predF32 = new Float32Array(n) as Float32Array<ArrayBuffer>;
  for (let i = 0; i < n; i++) predF32[i] = predMask[i] ? LABEL_PRED : 0;
  const predLabelTex = createScalarTexture(dev, predF32, dims);
  const predLabelTable = new Uint8Array(4 * 4);
  predLabelTable.set(
    [...PRED_COLOR.map((v) => Math.round(v * 255)), 255] as number[],
    LABEL_PRED * 4,
  );

  // 3D surfaces: both segmentations at 1/3 opacity so all three 3D layers stay legible
  // (LNQReview.py:148-152).
  const surfPal = new Float32Array(256 * 4);
  surfPal.set([...NIH_COLOR, SURFACE_3D_OPACITY], LABEL_NIH * 4);
  surfPal.set([...PRED_COLOR, SURFACE_3D_OPACITY], LABEL_PRED * 4);
  const both = new Uint8Array(n);
  for (let i = 0; i < n; i++) both[i] = predMask[i] ? LABEL_PRED : (nihMask && nihMask[i] ? LABEL_NIH : 0);
  const surfacesField = new RGBAVolumeField(
    bakeColorizeRGBA(dev, both, dims, surfPal, 1.5), dims, spacing,
    { ijkToRAS: ct.ijkToRAS, opacityUnitDistance: Math.min(...spacing), shade: [0.30, 0.78, 0.5, 28] },
  );

  const focus = labelExtentRAS(nihMask, predMask, dims, ct.ijkToRAS);
  const fields3d = [probField, surfacesField].filter(Boolean) as Array<ImageField | RGBAVolumeField>;

  return {
    caseId, anatomy, dims, spacing, ijkToRAS: ct.ijkToRAS, p2t, rasLo, rasHi,
    ctTex, ctRange, probTex, nihOverlayTex, predLabelTex, predLabelTable,
    probField, surfacesField, fields3d,
    hasProb: !!probTex,
    focusRAS: focus.center,
    focusRadiusMm: focus.radius,
    countAtThreshold(t) {
      if (!hist) return 0;
      return hist[Math.min(1024, Math.max(0, (t * 1024) | 0))];
    },
    setIsoBand(t) { probField?.setLUT(isoBandLUT(t)); },
    dispose() {
      ctTex.destroy(); probTex?.destroy(); nihOverlayTex?.destroy(); predLabelTex.destroy();
    },
  } as ReviewScene;
}

function toMask(d: Float32Array): Uint8Array {
  const m = new Uint8Array(d.length);
  for (let i = 0; i < d.length; i++) m[i] = d[i] > 0 ? 1 : 0;
  return m;
}

/** Bounding box (centre + half-extent, mm) of everything labelled, in RAS. */
function labelExtentRAS(nih: Uint8Array | null, pred: Uint8Array, dims: Vec3, m: number[]) {
  const [dx, dy] = dims;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < pred.length; i++) {
    if (!pred[i] && !(nih && nih[i])) continue;
    const k = (i / (dx * dy)) | 0, r = i - k * dx * dy, j = (r / dx) | 0, ii = r - j * dx;
    for (let a = 0; a < 3; a++) {
      const v = m[a * 4] * ii + m[a * 4 + 1] * j + m[a * 4 + 2] * k + m[a * 4 + 3];
      if (v < lo[a]) lo[a] = v;
      if (v > hi[a]) hi[a] = v;
    }
  }
  if (!Number.isFinite(lo[0])) return { center: [0, 0, 0] as Vec3, radius: 150 };
  return {
    center: lo.map((v, a) => (v + hi[a]) / 2) as Vec3,
    radius: Math.max(30, Math.max(...lo.map((v, a) => (hi[a] - v) / 2))),
  };
}

/** Log-space slider mapping, ported from LNQReviewLib/tools.py:99-123. */
export const LOG_MIN = -5.0;
export const LOG_MAX = 0.0;
export const SLIDER_TICKS = 1000;
export const THRESHOLD_MIN = 10 ** LOG_MIN;

export function sliderToThreshold(tick: number): number {
  const frac = Math.min(Math.max(tick / SLIDER_TICKS, 0), 1);
  return 10 ** (LOG_MIN + frac * (LOG_MAX - LOG_MIN));
}

export function thresholdToSlider(threshold: number): number {
  if (threshold <= 0) return 0;
  const frac = (Math.log10(threshold) - LOG_MIN) / (LOG_MAX - LOG_MIN);
  return Math.round(Math.min(Math.max(frac, 0), 1) * SLIDER_TICKS);
}
