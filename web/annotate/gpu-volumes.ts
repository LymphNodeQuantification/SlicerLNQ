/**
 * GPU textures for LNQ Annotate, sized for a full-resolution 512x512x~700 CT on a laptop:
 *
 *   CT          r16float, uploaded in 32 MB slabs (PCCT-Reader src/volumes.ts pattern). Exact for
 *               |HU| <= 2048, 2 HU steps above: display only, never measured from.
 *   labels      r8uint on the CT grid -> SliceRenderer.setLabelOverlay with a 256x2 palette, so
 *               the four bitplanes (and the selection/preview bits) colour without any rgba bake.
 *               Edits re-upload only the changed box.
 *               v2 palette: accepted clusters in their anatomy's colour, the cluster being edited
 *               (PREVIEW) as a light tint under its marching ants, rejected ones a faint red. The
 *               unset clusters (CAND) are NOT drawn here: the app outlines them on its canvas.
 *
 * Generic pieces here (half-float slab upload, box upload, bit palettes) are Phase C candidates
 * for SlicerLive.
 */
import { ANAT_MASK, type CaseState, PREVIEW, REJ, type Vec3i } from "./case-state.ts";
import { int16ToHalfTable } from "./half.ts";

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
  /** uploadAll false: the texture starts as zeros (as every new WebGPU texture does), for a label
   *  volume that is empty but for the boxes in st.changedBoxes (the caller uploads those). */
  constructor(private dev: GPUDevice, private st: CaseState, uploadAll = true) {
    const [dx, dy, dz] = st.dims;
    this.tex = dev.createTexture({ size: [dx, dy, dz], dimension: "3d", format: "r8uint", usage: U.TEXTURE_BINDING | U.COPY_DST });
    const sliceVox = dx * dy, step = Math.max(1, Math.floor((32 << 20) / sliceVox));
    for (let k = 0; uploadAll && k < dz; k += step) {
      const k1 = Math.min(dz, k + step);
      dev.queue.writeTexture({ texture: this.tex, origin: [0, 0, k] }, st.seg.subarray(k * sliceVox, k1 * sliceVox),
        { bytesPerRow: dx, rowsPerImage: dy }, [dx, dy, k1 - k]);
    }
    this.palette = dev.createTexture({ size: [256, 2], format: "rgba8unorm", usage: U.TEXTURE_BINDING | U.COPY_DST });
    this.writePalette();
  }

  /** Rejected clusters drawn (the Display panel's toggle). */
  showRejected = true;

  /** One palette entry per byte value. Accepted voxels: their anatomy's colour (only the anatomies
   *  `visible`); the cluster being edited (PREVIEW, no anatomy yet): a light tint of the colour it
   *  will get, under the marching ants; rejected (REJ): a faint red. Bit 7 (CAND, the unset
   *  clusters) and bit 4 never colour anything: unset clusters are outlined on the app's canvas. */
  writePalette() {
    const pal = new Uint8Array(256 * 2 * 4);
    const cols = this.st.models.map((m) => m.color);
    for (let v = 1; v < 256; v++) {
      let r = 0, g = 0, b = 0, n = 0, a = 0;
      for (let bit = 0; bit < 4; bit++) {
        if ((v & (1 << bit)) && this.visible[bit]) { const c = cols[bit]; r += c[0]; g += c[1]; b += c[2]; n++; }
      }
      if (n) { r /= n; g /= n; b /= n; a = 190; }
      else if ((v & PREVIEW) && !(v & ANAT_MASK)) {
        const c = this.previewColor, f = 0.45;
        r = c[0] + (255 - c[0]) * f; g = c[1] + (255 - c[1]) * f; b = c[2] + (255 - c[2]) * f; a = 150;
      } else if ((v & REJ) && !(v & ANAT_MASK) && this.showRejected) {
        r = 255; g = 60; b = 70; a = 90;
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

/** Merge the state's changed boxes into one (or null). Callers upload the labels for it. */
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
