/**
 * GPU textures for LNQ Annotate, sized for a full-resolution 512x512x~700 CT on a laptop:
 *
 *   CT          r16float, uploaded in 32 MB slabs (PCCT-Reader src/volumes.ts pattern). Exact for
 *               |HU| <= 2048, 2 HU steps above: display only, never measured from.
 *   labels      r8uint on the CT grid -> SliceRenderer.setLabelOverlay with a 256x2 palette, so
 *               the four bitplanes (and the selection/preview bits) colour without any rgba bake.
 *               Edits re-upload only the changed box.
 *   residual    r16float over the payload's residual bbox, the masked max code normalised to
 *               [0,1] in log space -> SliceRenderer.setForeground with an Inferno LUT (display
 *               only: thresholds and growing use the exact integer codes on the CPU).
 *
 * Generic pieces here (half-float slab upload, box upload, bit palettes) are Phase C candidates
 * for SlicerLive.
 */
import { patientToTextureFromIjkToRAS, type Mat4 } from "@slicerlive/render/mat4.ts";
import { ANAT_MASK, type CaseState, NEW, PREVIEW, REJ, SEL, type Vec3i } from "./case-state.ts";
import { int16ToHalfTable, toHalfBits } from "./half.ts";

const U = GPUTextureUsage;

export function createCtTexture(dev: GPUDevice, data: Int16Array, dims: Vec3i): { tex: GPUTexture; range: [number, number] } {
  const [dx, dy, dz] = dims;
  const tex = dev.createTexture({ size: [dx, dy, dz], dimension: "3d", format: "r16float", usage: U.TEXTURE_BINDING | U.COPY_DST });
  const int16Table = int16ToHalfTable();
  const sliceVox = dx * dy, step = Math.max(1, Math.floor((32 << 20) / (sliceVox * 2)));
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < dz; k += step) {
    const k1 = Math.min(dz, k + step), n = (k1 - k) * sliceVox, off = k * sliceVox;
    const half = new Uint16Array(n);
    for (let i = 0; i < n; i++) half[i] = int16Table[data[off + i] & 0xffff];
    dev.queue.writeTexture({ texture: tex, origin: [0, 0, k] }, half, { bytesPerRow: dx * 2, rowsPerImage: dy }, [dx, dy, k1 - k]);
    for (let i = off; i < off + n; i += 97) { const v = data[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
  }
  return { tex, range: [lo, hi] };
}

/** The CT texture from data already converted to half floats (annotate/prep.ts): upload only. */
export function createCtTextureFromHalf(dev: GPUDevice, half: Uint16Array, dims: Vec3i): GPUTexture {
  const [dx, dy, dz] = dims;
  const tex = dev.createTexture({ size: [dx, dy, dz], dimension: "3d", format: "r16float", usage: U.TEXTURE_BINDING | U.COPY_DST });
  const sliceVox = dx * dy, step = Math.max(1, Math.floor((64 << 20) / (sliceVox * 2)));
  for (let k = 0; k < dz; k += step) {
    const k1 = Math.min(dz, k + step);
    dev.queue.writeTexture({ texture: tex, origin: [0, 0, k] }, half.subarray(k * sliceVox, k1 * sliceVox),
      { bytesPerRow: dx * 2, rowsPerImage: dy }, [dx, dy, k1 - k]);
  }
  return tex;
}

export class LabelTexture {
  readonly tex: GPUTexture;
  readonly palette: GPUTexture;
  visible = [true, true, true, true];
  previewColor: [number, number, number] = [255, 255, 255];
  constructor(private dev: GPUDevice, private st: CaseState) {
    const [dx, dy, dz] = st.dims;
    this.tex = dev.createTexture({ size: [dx, dy, dz], dimension: "3d", format: "r8uint", usage: U.TEXTURE_BINDING | U.COPY_DST });
    const sliceVox = dx * dy, step = Math.max(1, Math.floor((32 << 20) / sliceVox));
    for (let k = 0; k < dz; k += step) {
      const k1 = Math.min(dz, k + step);
      dev.queue.writeTexture({ texture: this.tex, origin: [0, 0, k] }, st.seg.subarray(k * sliceVox, k1 * sliceVox),
        { bytesPerRow: dx, rowsPerImage: dy }, [dx, dy, k1 - k]);
    }
    this.palette = dev.createTexture({ size: [256, 2], format: "rgba8unorm", usage: U.TEXTURE_BINDING | U.COPY_DST });
    this.writePalette();
  }

  /** Which provenance layers are drawn (the Layers panel). */
  layers = { model: true, added: true, preview: true, rejected: true };
  /** An existing node is being re-thresholded: its PREVIEW is the new extent. The node keeps its
   *  own colour at the original extent (faded where the new extent drops it, a light tint where it
   *  adds), and the app draws the new extent as marching ants. */
  adjusting = false;

  /** One palette entry per byte value. The model's own p>=0.5 output is the anatomy colour at
   *  ~70 % strength; voxels the annotator ADDED are a brighter (half-way to white), fully opaque
   *  shade of the same colour; a grow preview is near-white tinted by its model; removed false
   *  positives are a faint red trace; the node being edited (SEL) is near-white. */
  writePalette() {
    const pal = new Uint8Array(256 * 2 * 4);
    const cols = this.st.models.map((m) => m.color);
    const L = this.layers;
    for (let v = 1; v < 256; v++) {
      let r = 0, g = 0, b = 0, n = 0, a = 0;
      for (let bit = 0; bit < 4; bit++) {
        if ((v & (1 << bit)) && this.visible[bit]) { const c = cols[bit]; r += c[0]; g += c[1]; b += c[2]; n++; }
      }
      if (n) {
        r /= n; g /= n; b /= n;
        if (v & NEW) {
          if (L.added) { r = r + (255 - r) * 0.55; g = g + (255 - g) * 0.55; b = b + (255 - b) * 0.55; a = 255; }
        } else if (L.model) a = 175;
        if (v & SEL) {
          if (this.adjusting) {
            // re-thresholding: the node at its ORIGINAL extent keeps its own colour (the new extent
            // is the marching-ants outline on top); the part the new extent drops is faded
            if (!(v & PREVIEW)) a = Math.round(a * 0.35);
          } else {
            // the node being EDITED: near-white and fully opaque, unmistakable in every view
            r = r + (255 - r) * 0.8; g = g + (255 - g) * 0.8; b = b + (255 - b) * 0.8; a = 255;
          }
        }
      } else if ((v & PREVIEW) && !(v & ANAT_MASK) && L.preview) {
        // a new node's extent: near-white tinted by its anatomy; while re-thresholding, what the
        // new extent ADDS to the node: a lighter, translucent tint inside the ants
        const c = this.previewColor, f = this.adjusting ? 0.5 : 0.7;
        r = c[0] + (255 - c[0]) * f; g = c[1] + (255 - c[1]) * f; b = c[2] + (255 - c[2]) * f; a = this.adjusting ? 150 : 255;
      } else if ((v & REJ) && !(v & ANAT_MASK) && L.rejected) {
        r = 255; g = 60; b = 70; a = 80;
      }
      if (!a) continue;
      const o = (256 + v) * 4;                       // row 1
      pal[o] = r; pal[o + 1] = g; pal[o + 2] = b; pal[o + 3] = a;
    }
    this.dev.queue.writeTexture({ texture: this.palette }, pal, { bytesPerRow: 256 * 4 }, [256, 2]);
  }

  /** Re-upload one box of the label volume (inclusive ijk bounds). */
  upload(lo: number[], hi: number[]) {
    uploadBox(this.dev, this.tex, this.st.seg, this.st.dims, lo, hi, 1);
  }
}

/** Merge the state's changed boxes into one (or null). Callers upload labels + residual for it. */
export function takeChangedBox(st: CaseState): { lo: number[]; hi: number[] } | null {
  const boxes = st.changedBoxes.splice(0);
  if (!boxes.length) return null;
  const lo = [...boxes[0].lo], hi = [...boxes[0].hi];
  for (const b of boxes) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], b.lo[a]); hi[a] = Math.max(hi[a], b.hi[a]); }
  return { lo, hi };
}

function uploadBox(dev: GPUDevice, tex: GPUTexture, src: Uint8Array, dims: Vec3i, lo: number[], hi: number[], _bpp: 1) {
  const [dx, dy] = dims;
  const bx = hi[0] - lo[0] + 1, by = hi[1] - lo[1] + 1, bz = hi[2] - lo[2] + 1;
  const buf = new Uint8Array(bx * by * bz);
  for (let z = 0; z < bz; z++) for (let y = 0; y < by; y++) {
    const s = ((z + lo[2]) * dy + (y + lo[1])) * dx + lo[0];
    buf.set(src.subarray(s, s + bx), (z * by + y) * bx);
  }
  dev.queue.writeTexture({ texture: tex, origin: lo as [number, number, number] }, buf, { bytesPerRow: bx, rowsPerImage: by }, [bx, by, bz]);
}

/** The residual display: masked max code over the payload's residual bbox, normalised to [0,1]
 *  in log space from the storage floor. Created empty: the caller fills it (update) the first time
 *  the heat layer is shown, which takes a couple of seconds for a whole scan. */
export class ResidualTexture {
  readonly tex: GPUTexture;
  readonly p2t: Mat4;
  readonly lo: Vec3i;
  readonly hi: Vec3i;
  readonly bdims: Vec3i;
  private readonly floor: number;
  constructor(private dev: GPUDevice, private st: CaseState) {
    const bb = st.meta["residual_bbox_1e-6"] ?? { lo: [0, 0, 0] as Vec3i, hi: st.dims.map((d) => d - 1) as Vec3i };
    this.lo = [...bb.lo] as Vec3i; this.hi = [...bb.hi] as Vec3i;
    this.bdims = [this.hi[0] - this.lo[0] + 1, this.hi[1] - this.lo[1] + 1, this.hi[2] - this.lo[2] + 1];
    this.floor = st.meta.quant.storage_floor_code;
    const m = st.meta.grid.ijkToRAS;
    // ijkToRAS of the sub-grid: same axes, origin moved to the bbox corner
    const sub = [...m];
    for (let r = 0; r < 3; r++) sub[r * 4 + 3] = m[r * 4] * this.lo[0] + m[r * 4 + 1] * this.lo[1] + m[r * 4 + 2] * this.lo[2] + m[r * 4 + 3];
    this.p2t = patientToTextureFromIjkToRAS(sub, this.bdims);
    this.tex = dev.createTexture({ size: this.bdims, dimension: "3d", format: "r16float", usage: U.TEXTURE_BINDING | U.COPY_DST });
  }

  /** Recompute + upload the display for a box (global ijk, clipped to the bbox), slab by slab. */
  update(lo: number[], hi: number[]) {
    const L = [0, 1, 2].map((a) => Math.max(lo[a], this.lo[a]));
    const H = [0, 1, 2].map((a) => Math.min(hi[a], this.hi[a]));
    if (L.some((v, a) => v > H[a])) return;
    const bx = H[0] - L[0] + 1, by = H[1] - L[1] + 1;
    const zStep = Math.max(1, Math.floor((16 << 20) / (bx * by * 2)));
    const span = 65535 - this.floor;
    for (let z0 = L[2]; z0 <= H[2]; z0 += zStep) {
      const z1 = Math.min(H[2], z0 + zStep - 1), bz = z1 - z0 + 1;
      const best = new Uint16Array(bx * by * bz);
      const tmp = new Uint16Array(bx * by * bz);
      for (let m = 0; m < 4; m++) {
        if (this.st.muted[m]) continue;
        this.st.sparse[m].extractBox(this.st.dims, [L[0], L[1], z0], [H[0], H[1], z1], tmp);
        for (let i = 0; i < tmp.length; i++) if (tmp[i] > best[i]) best[i] = tmp[i];
      }
      const half = new Uint16Array(best.length);
      const [dx, dy] = this.st.dims;
      for (let z = 0; z < bz; z++) for (let y = 0; y < by; y++) {
        const g = ((z + z0) * dy + (y + L[1])) * dx + L[0];
        const o = (z * by + y) * bx;
        for (let x = 0; x < bx; x++) {
          const c = best[o + x];
          if (c === 0 || (this.st.seg[g + x] & (ANAT_MASK | REJ))) continue;
          half[o + x] = toHalfBits(Math.max(0, (c - this.floor) / span));
        }
      }
      this.dev.queue.writeTexture({ texture: this.tex, origin: [L[0] - this.lo[0], L[1] - this.lo[1], z0 - this.lo[2]] },
        half, { bytesPerRow: bx * 2, rowsPerImage: by }, [bx, by, bz]);
    }
  }

  /** Window/level for "show codes >= c": [c..max] spans the LUT, below maps to black (add mode). */
  windowLevel(code: number): [number, number] {
    const d = Math.min(Math.max((code - this.floor) / (65535 - this.floor), 0), 0.999);
    return [Math.max(1 - d, 1e-6), (1 + d) / 2];
  }
}
